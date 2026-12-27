"""The hosted server: sign-in, the owner's approval, and what each kind of person may do."""
import json
import os
import tempfile
import time
import unittest
from unittest import mock

import pandas as pd
from flask import Flask, g
from pymongo.errors import PyMongoError

from ingestion import kaggle_ingestion
from ui import app as app_module
from ui import auth

H = {"X-Data-Kitchen": "1"}
OWNER, OWNER_PASSWORD = "owner@example.com", "owner-password-123"
ENV = {"DATA_KITCHEN_HOSTED": "1", "SECRET_KEY": "s" * 40, "ADMIN_EMAIL": OWNER, "ADMIN_PASSWORD": OWNER_PASSWORD,
       "DATA_KITCHEN_INSECURE_COOKIES": "1", "KAGGLE_KEY": "the-owners-key", "KAGGLE_USERNAME": "owner"}
CONFIG_KEYS = ("SESSION_COOKIE_NAME", "SESSION_COOKIE_HTTPONLY", "SESSION_COOKIE_SAMESITE", "SESSION_COOKIE_SECURE",
               "PERMANENT_SESSION_LIFETIME", "TRUSTED_HOSTS", "MAX_CONTENT_LENGTH")


class HostedCase(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        env = mock.patch.dict(os.environ, {**ENV, "DATA_KITCHEN_DATA": self.folder.name})
        env.start()
        self.addCleanup(env.stop)
        app = app_module.app
        saved = {key: app.config.get(key) for key in CONFIG_KEYS}
        wsgi, secret, behind = app.wsgi_app, app.secret_key, getattr(app, "_behind_proxy", False)

        def restore():
            app.config.update(saved)
            app.wsgi_app, app.secret_key, app._behind_proxy = wsgi, secret, behind
            app_module.RESULTS.clear()
        self.addCleanup(restore)
        for table in (auth._failures, auth._signups, auth._requests):
            table.clear()
        auth.configure(app)
        self.app = app

    # ----- helpers -----
    def client(self):
        return self.app.test_client()

    def post(self, client, url, **data):
        return client.post(url, data=data, headers=H)

    def login(self, client, email, password):
        return self.post(client, "/api/auth/login", email=email, password=password)

    def owner(self):
        client = self.client()
        self.assertEqual(self.login(client, OWNER, OWNER_PASSWORD).status_code, 200)
        return client

    def person(self, email="ana@example.com", password="ana-password-1", approve=True):
        self.assertEqual(self.post(self.client(), "/api/auth/signup", email=email, password=password).status_code, 200)
        if approve:
            self.assertEqual(self.post(self.owner(), "/api/admin/users", email=email, action="approve").status_code, 200)
            client = self.client()
            self.assertEqual(self.login(client, email, password).status_code, 200)
            return client


class SignInTests(HostedCase):
    def test_nothing_is_open_without_signing_in(self):
        client = self.client()
        page = client.get("/")
        self.assertEqual((page.status_code, page.headers["Location"]), (302, "/login"))
        blocked = self.post(client, "/api/inspect", kind="tables")
        self.assertEqual(blocked.status_code, 401)
        self.assertTrue(blocked.get_json()["login"])
        for url in ("/api/admin/users", "/admin", "/api/auth/password"):
            self.assertIn(client.get(url).status_code, (302, 401, 405), url)
        self.assertEqual(client.get("/login").status_code, 200)
        self.assertEqual(client.get("/healthz").data, b"ok")
        self.assertEqual(client.get("/static/app.js").status_code, 200)

    def test_asking_for_access_then_approval(self):
        client = self.client()
        reply = self.post(client, "/api/auth/signup", email="Ana@Example.com ", password="ana-password-1", name="Ana <b>")
        self.assertTrue(reply.get_json()["ok"])
        waiting = self.login(client, "ana@example.com", "ana-password-1")
        self.assertEqual(waiting.status_code, 403)
        self.assertTrue(waiting.get_json()["pending"])
        self.assertEqual(client.get("/").status_code, 302)
        listed = {u["email"]: u for u in self.owner().get("/api/admin/users").get_json()["users"]}
        self.assertEqual(listed["ana@example.com"]["status"], "pending")
        self.assertEqual(listed["ana@example.com"]["name"], "Ana")  # no markup survives
        self.assertNotIn("hash", listed["ana@example.com"])
        self.post(self.owner(), "/api/admin/users", email="ana@example.com", action="approve")
        self.assertEqual(self.login(client, "ana@example.com", "ana-password-1").status_code, 200)
        page = client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn(b'data-owner="0"', page.data)
        self.assertNotIn(b"local-uri", page.data)
        self.assertIn(b"ana@example.com", page.data)

    def test_wrong_passwords_say_nothing_about_who_exists(self):
        self.person()
        client = self.client()
        wrong = self.login(client, "ana@example.com", "nope-nope-nope")
        unknown = self.login(client, "nobody@example.com", "nope-nope-nope")
        self.assertEqual((wrong.status_code, unknown.status_code), (401, 401))
        self.assertEqual(wrong.get_json(), unknown.get_json())
        again = self.post(client, "/api/auth/signup", email="ana@example.com", password="another-pass-9")
        self.assertTrue(again.get_json()["ok"])  # same answer for a taken email
        self.assertEqual(self.login(self.client(), "ana@example.com", "another-pass-9").status_code, 401)

    def test_repeated_wrong_passwords_lock_the_account(self):
        self.person()
        client = self.client()
        for _ in range(auth.LOGIN_FAILURES):
            self.assertEqual(self.login(client, "ana@example.com", "wrong-wrong-1").status_code, 401)
        locked = self.login(client, "ana@example.com", "ana-password-1")
        self.assertEqual(locked.status_code, 429)
        self.assertIn("minutes", locked.get_json()["error"])

    def test_signup_checks_and_limits(self):
        client = self.client()
        self.assertEqual(self.post(client, "/api/auth/signup", email="not-an-email", password="long-enough-pass").status_code, 400)
        self.assertEqual(self.post(client, "/api/auth/signup", email="a@example.com", password="short").status_code, 400)
        auth._signups.clear()
        for n in range(auth.SIGNUPS_PER_HOUR):
            self.assertEqual(self.post(client, "/api/auth/signup", email=f"p{n}@example.com", password="long-enough-pass").status_code, 200)
        self.assertEqual(self.post(client, "/api/auth/signup", email="late@example.com", password="long-enough-pass").status_code, 429)

    def test_passwords_are_stored_hashed(self):
        self.person()
        rows = auth._rows("SELECT hash FROM users")
        self.assertTrue(all(r["hash"].startswith(("scrypt:", "pbkdf2:")) for r in rows))
        self.assertFalse(any("ana-password-1" in r["hash"] or OWNER_PASSWORD in r["hash"] for r in rows))

    def test_changing_your_own_password(self):
        client = self.person()
        self.assertEqual(self.post(client, "/api/auth/password", current="wrong", new="new-password-12").status_code, 403)
        self.assertEqual(self.post(client, "/api/auth/password", current="ana-password-1", new="new-password-12").status_code, 200)
        self.assertEqual(client.get("/").status_code, 200)  # this session carries on
        self.assertEqual(self.login(self.client(), "ana@example.com", "ana-password-1").status_code, 401)
        self.assertEqual(self.login(self.client(), "ana@example.com", "new-password-12").status_code, 200)

    def test_sign_out(self):
        client = self.person()
        self.post(client, "/api/auth/logout")
        self.assertEqual(client.get("/").status_code, 302)


class OwnerTests(HostedCase):
    def test_only_the_owner_sees_the_people_page(self):
        ana = self.person()
        self.assertEqual(ana.get("/admin").status_code, 403)
        self.assertEqual(ana.get("/api/admin/users").status_code, 403)
        self.assertEqual(self.post(ana, "/api/admin/users", email=OWNER, action="block").status_code, 403)
        owner = self.owner()
        self.assertEqual(owner.get("/admin").status_code, 200)
        self.assertIn(b'data-owner="1"', owner.get("/").data)
        self.assertIn(b"local-uri", owner.get("/").data)

    def test_blocking_signs_someone_out_at_once(self):
        ana = self.person()
        self.assertEqual(ana.get("/").status_code, 200)
        self.post(self.owner(), "/api/admin/users", email="ana@example.com", action="block")
        self.assertEqual(ana.get("/").status_code, 302)
        self.assertEqual(self.login(self.client(), "ana@example.com", "ana-password-1").status_code, 403)

    def test_remove_and_reset(self):
        ana = self.person()
        owner = self.owner()
        reset = self.post(owner, "/api/admin/users", email="ana@example.com", action="reset").get_json()
        self.assertEqual(ana.get("/").status_code, 302)  # the old session ends
        self.assertEqual(self.login(self.client(), "ana@example.com", "ana-password-1").status_code, 401)
        self.assertEqual(self.login(self.client(), "ana@example.com", reset["password"]).status_code, 200)
        self.post(owner, "/api/admin/users", email="ana@example.com", action="delete")
        self.assertEqual(self.login(self.client(), "ana@example.com", reset["password"]).status_code, 401)
        self.assertEqual(self.post(owner, "/api/admin/users", email="ana@example.com", action="delete").status_code, 400)

    def test_the_owner_cannot_be_changed_from_the_page(self):
        owner = self.owner()
        for action in ("block", "delete", "reset"):
            self.assertEqual(self.post(owner, "/api/admin/users", email=OWNER, action=action).status_code, 400, action)
        self.assertEqual(self.post(owner, "/api/auth/password", current=OWNER_PASSWORD, new="something-else-123").status_code, 400)

    def test_a_new_owner_password_in_the_secrets_replaces_the_old_one(self):
        old = self.owner()
        with mock.patch.dict(os.environ, {"ADMIN_PASSWORD": "a-brand-new-password-1"}):
            auth.configure(self.app)
        self.assertEqual(old.get("/").status_code, 302)
        self.assertEqual(self.login(self.client(), OWNER, OWNER_PASSWORD).status_code, 401)
        self.assertEqual(self.login(self.client(), OWNER, "a-brand-new-password-1").status_code, 200)

    def test_only_the_named_email_is_the_owner(self):
        self.person()
        with mock.patch.dict(os.environ, {"ADMIN_EMAIL": "ana@example.com", "ADMIN_PASSWORD": "ana-is-the-owner-1"}):
            auth.configure(self.app)
        rows = {r["email"]: r["role"] for r in auth._rows("SELECT email, role FROM users")}
        self.assertEqual(rows, {OWNER: "user", "ana@example.com": "admin"})


class ProtectionTests(HostedCase):
    def test_custom_python_is_for_the_owner_only(self):
        ana, owner = self.person(), self.owner()
        for steps in ('[["custom", {"code": "x"}]]', '[{"name": "custom", "params": {}}]', '["custom"]'):
            self.assertEqual(self.post(ana, "/api/process", steps=steps, id="x").status_code, 403, steps)
            self.assertNotEqual(self.post(owner, "/api/process", steps=steps, id="x").status_code, 403, steps)
        harmless = self.post(ana, "/api/process", steps='[["drop_duplicates", {"columns": ["custom"]}]]', id="x")
        self.assertEqual(harmless.status_code, 410)  # past the gate; only the dataset is missing

    def test_the_servers_kaggle_key_is_never_used(self):
        self.assertFalse([k for k in os.environ if k.startswith("KAGGLE")])
        self.assertEqual(kaggle_ingestion._auth("", "", environment=False), {})
        with mock.patch.dict(os.environ, {"KAGGLE_KEY": "mine", "KAGGLE_USERNAME": "me"}):
            self.assertEqual(kaggle_ingestion._auth("", "", environment=True), {"auth": ("me", "mine")})
            self.assertEqual(kaggle_ingestion._auth("", "", environment=False), {})
            self.assertEqual(kaggle_ingestion._auth("you", "yours", environment=False), {"auth": ("you", "yours")})
        for client in (self.person(), self.owner()):  # not even for the owner
            with mock.patch.object(kaggle_ingestion.requests, "get") as network:
                reply = self.post(client, "/api/kaggle/verify", username="", key="")
            self.assertEqual(reply.status_code, 400)
            self.assertIn("Enter a Kaggle API key", reply.get_json()["error"])
            network.assert_not_called()

    def test_a_visitor_key_is_sent_only_to_kaggle(self):
        ana = self.person()
        response = mock.Mock(status_code=200, ok=True)
        with mock.patch.object(kaggle_ingestion.requests, "get", return_value=response) as network:
            self.assertEqual(self.post(ana, "/api/kaggle/verify", username="ana", key="her-key").status_code, 200)
        self.assertEqual(network.call_args.kwargs["auth"], ("ana", "her-key"))
        self.assertTrue(network.call_args.args[0].startswith("https://www.kaggle.com/"))

    def test_visitors_save_only_to_their_own_atlas_database(self):
        ana, owner = self.person(), self.owner()
        for fields, text in (({}, "your own MongoDB cloud link"),
                             ({"local_uri": "mongodb://localhost:27017"}, "only works on your own computer"),
                             ({"cloud_uri": "mongodb://10.0.0.5:27017"}, "Only mongodb+srv://"),
                             ({"cloud_uri": "mongodb+srv://u:p@c.example.net", "local_uri": "mongodb://x"}, "only works on your own computer")):
            reply = self.post(ana, "/api/mongo/test", **fields)
            self.assertEqual(reply.status_code, 400, fields)
            self.assertIn(text, reply.get_json()["error"])
        client = mock.Mock()
        client.admin.command.side_effect = PyMongoError("down")
        with mock.patch.object(app_module, "open_client", return_value=client) as opened:
            reply = self.post(ana, "/api/mongo/test", cloud_uri="mongodb+srv://u:p@c.example.net")
            self.assertEqual(reply.status_code, 200)
            opened.assert_called_once_with("mongodb+srv://u:p@c.example.net")
            self.assertNotIn("p@c.example", reply.get_data(as_text=True))  # the link is never echoed back
        with mock.patch.object(app_module, "open_client", return_value=client) as opened:
            self.post(owner, "/api/mongo/test")  # the owner may use the server's default
            opened.assert_called_once_with(app_module.MONGO_URI)

    def test_results_belong_to_the_person_who_made_them(self):
        ana, bob = self.person(), self.person("bob@example.com", "bob-password-1")
        app_module.RESULTS["mine"] = {"kind": "tables", "cleaned": [("a", pd.DataFrame({"x": [1]}))], "recipe": "{}", "owner": "ana@example.com"}
        self.assertEqual(self.post(ana, "/api/recipe", id="mine").status_code, 200)
        self.assertEqual(self.post(bob, "/api/recipe", id="mine").status_code, 410)
        self.assertEqual(self.post(bob, "/api/download", id="mine").status_code, 410)

    def test_each_person_keeps_only_a_few_results_in_memory(self):
        with self.app.test_request_context():
            g.user = {"email": "ana@example.com"}
            ids = [app_module.remember({"kind": "tables", "cleaned": None}) for _ in range(5)]
            g.user = {"email": "bob@example.com"}
            bobs = app_module.remember({"kind": "tables", "cleaned": None})
        self.assertEqual([i in app_module.RESULTS for i in ids], [False, False, True, True, True])
        self.assertIn(bobs, app_module.RESULTS)

    def test_cross_site_posts_and_other_hosts_are_refused(self):
        client = self.client()
        self.assertEqual(client.post("/api/auth/login", data={"email": OWNER, "password": OWNER_PASSWORD}).status_code, 403)
        self.assertEqual(client.get("/healthz", base_url="http://evil.example").status_code, 400)
        self.assertEqual(client.get("/healthz", base_url="https://someone-datakitchen.hf.space").status_code, 200)

    def test_cookies_and_headers(self):
        with mock.patch.dict(os.environ, {"DATA_KITCHEN_INSECURE_COOKIES": "0"}):
            auth.configure(self.app)
        reply = self.login(self.client(), OWNER, OWNER_PASSWORD)
        cookie = reply.headers["Set-Cookie"]
        for flag in ("HttpOnly", "Secure", "SameSite=Lax"):
            self.assertIn(flag, cookie)
        self.assertEqual(reply.headers["Cache-Control"], "no-store")
        self.assertEqual(reply.headers["X-Content-Type-Options"], "nosniff")
        self.assertIn("frame-ancestors", reply.headers["Content-Security-Policy"])
        self.assertNotEqual(self.client().get("/static/app.js").headers.get("Cache-Control"), "no-store")  # files can be cached

    def test_too_many_requests_are_slowed(self):
        ana = self.person()
        auth._requests["ana@example.com"].extend([time.time()] * auth.REQUESTS_PER_MINUTE)
        self.assertEqual(self.post(ana, "/api/mongo/test", cloud_uri="mongodb+srv://x").status_code, 429)


class SetupTests(unittest.TestCase):
    def check(self, **changes):
        env = {**ENV, "DATA_KITCHEN_DATA": tempfile.mkdtemp(), **changes}
        with mock.patch.dict(os.environ, env):
            for name in [k for k, v in env.items() if v is None]:
                os.environ.pop(name, None)
            auth.configure(Flask("throwaway"))

    def test_the_server_will_not_start_with_missing_or_weak_secrets(self):
        for changes, text in (({"SECRET_KEY": "short"}, "SECRET_KEY"), ({"ADMIN_EMAIL": ""}, "ADMIN_EMAIL"),
                              ({"ADMIN_EMAIL": "nope"}, "valid email"), ({"ADMIN_PASSWORD": "tooshort"}, "ADMIN_PASSWORD")):
            with self.assertRaisesRegex((RuntimeError, ValueError), text):
                self.check(**changes)
        self.check()  # and it starts with good ones


class OnYourOwnComputerTests(unittest.TestCase):
    def test_nothing_changes_without_the_hosted_switch(self):
        with mock.patch.dict(os.environ, {"DATA_KITCHEN_HOSTED": "0"}):
            client = app_module.app.test_client()
            page = client.get("/")
            self.assertEqual(page.status_code, 200)
            self.assertIn(b'data-owner="1"', page.data)
            self.assertIn(b"local-uri", page.data)
            self.assertNotIn(b"sign-out", page.data)
            self.assertEqual(client.get("/login").status_code, 302)
            self.assertEqual(client.get("/admin").status_code, 404)  # no accounts here
            self.assertEqual(client.get("/api/admin/users").status_code, 404)
            self.assertEqual(client.post("/api/auth/signup", data={"email": "a@b.co", "password": "long-enough-pass"}, headers=H).status_code, 404)
            self.assertTrue(auth.is_admin())
            self.assertTrue(app_module.server_key())
            self.assertEqual(json.loads(client.post("/api/process", data={"id": "x"}, headers=H).data)["error"][:12], "This session")


if __name__ == "__main__":
    unittest.main()
