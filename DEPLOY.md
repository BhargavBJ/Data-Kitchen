# Putting Data Kitchen online (Hugging Face Spaces)

The hosted version is invite-only. People ask for access with an email and password; nobody gets in until you
approve them at `/admin`. Run on your own computer (no `DATA_KITCHEN_HOSTED`), nothing changes: no login, everything allowed.

## What a signed-in person can and cannot do

| | Approved user | You (owner) |
|---|---|---|
| All table, image, text and audio steps | yes | yes |
| Kaggle datasets | with **their own** key | with **your own typed** key: the server's key is never used for anyone |
| Save to MongoDB | their own `mongodb+srv://` link | also the server's default (`MONGO_URI`) and local links |
| Your own Python step | no | yes |
| Approve, block, reset or remove people (`/admin`) | no | yes |

A person only ever sees their own cooked datasets, and each keeps at most 3 in memory.

## Setting it up

1. **Create the Space** at huggingface.co/new-space: SDK **Docker**, template **Blank**.
2. **Add secrets** (Space → Settings → Variables and secrets → *New secret*):
   * `SECRET_KEY`: a long random string. Make one with
     `python -c "import secrets; print(secrets.token_urlsafe(48))"`
   * `ADMIN_EMAIL`: your email. It is the only owner.
   * `ADMIN_PASSWORD`: at least 12 characters. This is how you sign in as the owner. Change it here and
     it changes on the next restart, and signs your old sessions out.
   * Optional `MONGO_URI`: your own database, for you only.
   * Do **not** add any `KAGGLE_*` value; the server would ignore it anyway.
3. **Send the code**, from this folder, after committing:
   `deploy/huggingface/push.sh https://huggingface.co/spaces/<you>/<space>`
   Git asks for your Hugging Face username and an access token (Settings → Access Tokens, *write*) as the password.
   The Space builds, which takes a few minutes the first time.
4. **Open the Space's own address**, `https://<you>-<space>.hf.space`, not the huggingface.co page that frames it:
   browsers do not keep sign-in cookies for a page inside someone else's page.
5. **Sign in** with `ADMIN_EMAIL` and `ADMIN_PASSWORD`. Share the address; when someone asks for access, open **People**
   and approve them.

## Things to know

* **The list of people is on the Space's disk.** On a free Space the disk is cleared whenever it restarts (after
  about two days idle, or on every new deploy). You can always sign in again, because the owner comes from the
  secrets, but approved users have to ask again. Hugging Face *persistent storage* (paid) is mounted at `/data` and
  is used automatically; then people survive restarts.
* **Memory.** Datasets are held in memory while someone works; a big audio set used over 1 GB. A free Space has
  16 GB; uploads are limited to 200 MB (`DATA_KITCHEN_MAX_UPLOAD_MB`).
* **Image "model checks"** need PyTorch, which is left out of the image to keep it small; those steps say so.
* **Passwords** are stored hashed (scrypt). The owner can make a temporary password for someone who forgets theirs.
  After five wrong passwords an address or email is locked for 15 minutes.
* There is no email sending, so nobody is told by email when approved; tell them yourself.
