import io
import tempfile
import unittest
import zipfile

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from engine import audio_features, audio_more, audio_steps
from engine.audio_export import export
from tests.test_audio import RATE, clip, dominant, level, run, tone, voice, write


def band_level(samples, frequency):
    """Level (dB) of one frequency in a clip."""
    spectrum = np.abs(np.fft.rfft(samples * np.hanning(len(samples))))
    frequencies = np.fft.rfftfreq(len(samples), 1 / RATE)
    return 20 * np.log10(spectrum[np.abs(frequencies - frequency) <= 3].max() + 1e-12)


class Base(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.count = 0

    def make(self, samples, label="a", split="train", rate=RATE, name=None):
        self.count += 1
        return clip(write(self.folder.name, name or f"c{self.count}.wav", samples, rate), label, split)

    def apply(self, samples, *steps, rate=RATE):
        kept, _ = run([self.make(samples, rate=rate)], *steps)
        return kept[0].render()[0]


class MeasureTests(Base):
    def test_every_measure_removes_its_fault_and_keeps_good_clips(self):
        random = np.random.default_rng(3)
        v = voice(1)
        white = (random.normal(size=2 * RATE) * 0.2).astype(np.float32)
        gaps = v.copy()
        for start in range(2000, 30000, 6000):
            gaps[start:start + 320] = 0
        clicky = v.copy()
        clicky[random.integers(100, len(v) - 100, 30)] = 0.8
        faults = {
            "too quiet (average level below, dB)": v * 0.001,
            "flat dynamics (crest factor below, dB)": np.sign(tone(200, 2)) * 0.5,
            "low signal to noise (below, dB; steady sounds like rain score low)": v * 0.3 + white * 1.5,
            "DC offset (above)": v * 0.5 + 0.2,
            "noise-like (spectral flatness above; also rain, wind, static)": white,
            "low bandwidth (content stops below, kHz)": resample_poly(resample_poly(v, 1, 2), 2, 1).astype(np.float32),
            "hiss (zero-crossing rate above)": white,
            "dropouts (short digital gaps above, %)": gaps,
            "clicks and pops (per second above; also typing, crackling)": clicky,
            "mains hum (energy at 50/60 Hz above, %)": tone(50, 2, level=0.5) + v * 0.1,
            "stereo imbalance (above, dB)": np.stack([v, v * 0.1], axis=1),
            "out-of-phase stereo (correlation below)": np.stack([v, -v], axis=1),
            "little voiced speech (below, %; for speech datasets)": white,
            "low bit depth (bits below)": np.round(v * 32) / 32,
            "stuck samples (repeated values above, %)": np.repeat(v[::4], 4),
            "long silence inside (above, seconds)": np.concatenate([v[:RATE], np.zeros(4 * RATE, np.float32), v[:RATE]]),
        }
        self.assertEqual(set(faults) | {"low sample rate (below, Hz)"}, set(audio_more.MEASURES))
        good = [self.make(voice(n)) for n in range(2, 6)] + [self.make(np.stack([voice(7), voice(7)], axis=1))]
        for measure, samples in faults.items():
            bad = self.make(samples.astype(np.float32))
            kept, removed = run(good + [bad], ("remove_by_measure", {"measure": measure, "limit": 0}))
            self.assertEqual([c.name for c, _ in removed], [bad.name], measure)
            self.assertEqual(len(kept), len(good), measure)
        low = self.make(voice(8, rate=8000), rate=8000)
        _, removed = run(good + [low], ("remove_by_measure", {"measure": "low sample rate (below, Hz)", "limit": 0}))
        self.assertEqual([c.name for c, _ in removed], [low.name])
        self.assertIn("8e+03 Hz", removed[0][1])

    def test_a_limit_that_removes_everything_is_refused(self):
        clips = [self.make(voice(n)) for n in range(3)]
        with self.assertRaisesRegex(ValueError, "every clip is past the limit"):
            run(clips, ("remove_by_measure", {"measure": "too quiet (average level below, dB)", "limit": -1}))
        kept, removed = run(clips, ("remove_by_measure", {"measure": "too quiet (average level below, dB)", "limit": -100}))
        self.assertEqual((len(kept), len(removed)), (3, 0))


class FilterTests(Base):
    def test_filters_do_what_they_say(self):
        mix = tone(100, 2, level=0.2) + tone(1000, 2, level=0.2) + tone(6000, 2, level=0.2)

        def change(method, frequency=4000, samples=mix):
            out = self.apply(samples, ("filter_more", {"method": method, "frequency": frequency}))
            return {f: band_level(out, f) - band_level(samples, f) for f in (100, 1000, 6000)}

        low = change("low-pass (cut above)", 2000)
        self.assertLess(low[6000], -30)
        self.assertGreater(low[1000], -1)
        stop = change("band-stop (remove a band around)", 1000)
        self.assertLess(stop[1000], -20)
        self.assertGreater(min(stop[100], stop[6000]), -1)
        band = change("band-pass (keep an octave each side)", 1000)
        self.assertGreater(band[1000], -1)
        self.assertLess(max(band[100], band[6000]), -20)
        phone = change("telephone band (300-3400 Hz)")
        self.assertLess(max(phone[100], phone[6000]), -15)
        self.assertGreater(phone[1000], -1)
        bass = change("bass boost below (+6 dB)", 300)
        self.assertGreater(bass[100] - bass[6000], 4)
        treble = change("treble boost above (+6 dB)", 3000)
        self.assertGreater(treble[6000] - treble[100], 4)
        weighted = change("A-weighting (as people hear it)")
        self.assertLess(weighted[100], weighted[1000] - 15)
        self.assertAlmostEqual(weighted[1000], 0, delta=1.5)

    def test_dc_emphasis_and_peaks(self):
        offset = self.apply(voice(1) * 0.5 + 0.2, ("filter_more", {"method": "remove DC offset", "frequency": 4000}))
        self.assertLess(abs(offset.mean()), 0.001)
        v = voice(2) * 0.5
        emphasised = self.apply(v, ("filter_more", {"method": "pre-emphasis (lift the highs)", "frequency": 4000}))
        back = audio_more.FILTERS["de-emphasis (undo pre-emphasis)"](emphasised.astype(np.float64), RATE, 4000) / 0.03
        np.testing.assert_allclose(back[100:], v[100:], atol=0.01)
        loud = self.apply(tone(100, 1, level=0.95), ("filter_more", {"method": "bass boost below (+6 dB)", "frequency": 300}))
        self.assertLessEqual(np.abs(loud).max(), 0.991)
        with self.assertRaises(ValueError):
            run([self.make(v)], ("filter_more", {"method": "nope", "frequency": 4000}))


class RepairTests(Base):
    def repaired(self, samples, method, strength=1.0):
        return self.apply(samples.astype(np.float32), ("repair_audio", {"method": method, "strength": strength}))

    def test_clicks_clipping_and_dropouts(self):
        clean = tone(440, 1, level=0.4)
        clicky = clean.copy()
        clicky[np.arange(500, 15000, 1500)] = 0.95
        fixed = self.repaired(clicky, "remove clicks and pops")
        self.assertLess(np.abs(fixed - clean).max(), 0.05)
        self.assertGreater(np.abs(clicky - clean).max(), 0.5)

        clipped = np.clip(tone(200, 1, level=0.6), -0.45, 0.45)
        restored = self.repaired(clipped, "repair clipped peaks")
        flat = np.isclose(np.abs(np.diff(clipped)), 0) & (np.abs(clipped[1:]) > 0.44)
        self.assertGreater(flat.sum(), 1000)  # before: long flat tops
        self.assertLess((np.isclose(np.abs(np.diff(restored)), 0, atol=1e-5) & (np.abs(restored[1:]) > 0.3)).sum(), 20)
        self.assertLessEqual(np.abs(restored).max(), 0.991)
        truth = tone(200, 1, level=0.6)
        scale = np.abs(restored).max() / np.abs(truth).max()
        self.assertLess(np.abs(restored / scale - truth).mean(), np.abs(clipped - truth).mean())

        gappy = clean.copy()
        gappy[4000:4200] = 0
        bridged = self.repaired(gappy, "bridge short dropouts")
        self.assertFalse(np.any(bridged[4000:4200] == 0))

    def test_noise_dynamics_and_separation(self):
        random = np.random.default_rng(0)
        bursts = tone(500, 2, level=0.5) * (np.arange(2 * RATE) % RATE < RATE // 2)
        noisy = bursts + random.normal(size=2 * RATE) * 0.02
        quiet_part = slice(RATE // 2 + 2000, RATE - 2000)
        for method in ("spectral subtraction (steady noise)", "spectral Wiener filter (steady noise)",
                       "noise gate (silence between sounds)"):
            out = self.repaired(noisy, method, 1.5)
            self.assertLess(level(out[quiet_part]), level(noisy[quiet_part]) - 6, method)
            self.assertGreater(level(out[:RATE // 2]), level(noisy[:RATE // 2]) - 2, method)
        steps = tone(300, 2, level=0.6) * np.where(np.arange(2 * RATE) < RATE, 1.0, 0.05)
        loud_quiet = level(steps[:RATE]) - level(steps[RATE:])
        squeezed = self.repaired(steps, "compress dynamics (even out loud and quiet)", 2)
        self.assertLess(level(squeezed[:RATE]) - level(squeezed[RATE:]), loud_quiet - 6)
        widened = self.repaired(steps, "expand dynamics (push down quiet parts)", 1)
        self.assertGreater(level(widened[:RATE]) - level(widened[RATE:]), loud_quiet + 3)
        ridden = self.repaired(steps, "automatic level (ride the gain)")
        self.assertLess(abs(level(ridden[RATE // 2:RATE - 6000]) - level(ridden[RATE + 6000:])), loud_quiet / 2)
        limited = self.repaired(tone(300, 1, level=0.99), "soft limiter (round off peaks)")
        self.assertLessEqual(np.abs(limited).max(), 10 ** (-3 / 20) + 1e-4)

        hits = np.zeros(2 * RATE, np.float32)
        hits[np.arange(1000, 2 * RATE, 4000)] = 0.9
        mixed = tone(800, 2, level=0.2) + hits
        tonal = self.repaired(mixed, "keep the tonal part (harmonic)")
        percussive = self.repaired(mixed, "keep the hits (percussive)")
        self.assertGreater(band_level(tonal, 800), band_level(percussive, 800) + 6)
        self.assertGreater(np.abs(percussive[995:1005]).max(), np.abs(tonal[995:1005]).max())

    def test_fade_and_centre(self):
        faded = self.repaired(tone(300, 1, level=0.5), "fade in and out")
        self.assertLess(np.abs(faded[:20]).max(), 0.01)
        self.assertLess(np.abs(faded[-20:]).max(), 0.01)
        centre, side = voice(1), voice(2) * 0.3
        stereo = np.stack([centre + side, centre - side], axis=1)
        out = self.repaired(stereo, "remove the centre (stereo vocals)")
        np.testing.assert_allclose(out[:, 0], side, atol=1e-3)
        mono = voice(3)
        np.testing.assert_allclose(self.repaired(mono, "remove the centre (stereo vocals)"), mono, atol=1e-4)


class ShapeTests(Base):
    def test_split_on_silences_and_lengths(self):
        v = voice(1, seconds=1)
        v[:200] = 0
        speech = np.concatenate([tone(300, 0.8), np.zeros(RATE, np.float32), tone(500, 1.2), np.zeros(RATE // 2, np.float32)])
        source = self.make(speech)
        kept, _ = run([source], ("shape_more", {"method": "split on silences", "seconds": 30}))
        self.assertEqual(len(kept), 2)
        self.assertEqual({c.group for c in kept}, {source.recording()})
        lengths = sorted(c.render()[0].shape[0] / RATE for c in kept)
        self.assertAlmostEqual(lengths[0], 0.9, delta=0.1)
        self.assertAlmostEqual(lengths[1], 1.3, delta=0.1)
        self.assertAlmostEqual(dominant(kept[1].render()[0], RATE), 500, delta=10)
        capped, _ = run([source], ("shape_more", {"method": "split on silences", "seconds": 0.5}))
        self.assertTrue(all(c.render()[0].shape[0] <= 0.5 * RATE + 1 for c in capped))

        burst = np.concatenate([tone(300, 1, level=0.05), tone(300, 0.5, level=0.8), tone(300, 2, level=0.05)])
        loudest = self.apply(burst, ("shape_more", {"method": "keep the loudest part", "seconds": 0.5}))
        self.assertEqual(len(loudest), RATE // 2)
        self.assertGreater(np.abs(loudest).mean(), 0.4)
        centred = self.apply(burst, ("shape_more", {"method": "centre on the loudest moment", "seconds": 4}))
        self.assertEqual(len(centred), 4 * RATE)
        short = tone(300, 0.3)
        for method in ("loop short clips to length", "pad both sides to length", "pad by reflecting to length"):
            out = self.apply(short, ("shape_more", {"method": method, "seconds": 1}))
            self.assertEqual(len(out), RATE, method)
        padded = self.apply(short, ("shape_more", {"method": "pad both sides to length", "seconds": 1}))
        self.assertEqual(padded[0], 0)
        self.assertEqual(padded[-1], 0)
        looped = self.apply(short, ("shape_more", {"method": "loop short clips to length", "seconds": 1}))
        np.testing.assert_allclose(looped[len(short):2 * len(short)], short, atol=1e-4)


class AugmentTests(Base):
    def test_every_change_is_training_only_repeatable_and_audible(self):
        train = [self.make(voice(n), label="ab"[n % 2]) for n in range(4)]
        test = self.make(voice(9), split="test")
        for method in audio_more.AUGMENTS:
            kept, _ = run(train + [test], ("augment_more", {"method": method, "strength": 1}))
            made = [c for c in kept if c.augmented]
            self.assertEqual(len(made), 4, method)
            self.assertTrue(all(c.split == "train" for c in made), method)
            again, _ = run(train + [test], ("augment_more", {"method": method, "strength": 1}))
            for first, second in zip(made, [c for c in again if c.augmented]):
                one, two = first.render()[0], second.render()[0]
                np.testing.assert_array_equal(one, two)
                original = next(c for c in train if c.recording() == first.group).render()[0]
                self.assertTrue(np.isfinite(one).all() and np.abs(one).max() <= 1, method)
                self.assertEqual(len(one), len(original), method)
                self.assertFalse(np.allclose(one, original, atol=1e-3), method)

    def test_mixing_needs_a_partner(self):
        lonely = [self.make(voice(1), label="a")]
        kept, _ = run(lonely, ("augment_more", {"method": "mix with a clip of the same class", "strength": 1}))
        self.assertEqual(len(kept), 1)
        kept, _ = run(lonely, ("augment_more", {"method": "background from another class", "strength": 1}))
        self.assertEqual(len(kept), 1)
        reversed_copy = run(lonely, ("augment_more", {"method": "reversed", "strength": 1}))[0][1].render()[0]
        np.testing.assert_allclose(reversed_copy, lonely[0].render()[0][::-1], atol=1e-6)


class ExportTests(Base):
    def cook(self, *steps):
        clips = [self.make(voice(n, seconds=1 + n % 2), label="ab"[n % 2], split="train" if n < 4 else "test") for n in range(6)]
        options = {}
        kept, removed, _ = __import__("engine.audio", fromlist=["clean"]).clean(clips, list(steps), options)
        target = io.BytesIO()
        export(kept, removed, target, options)
        return zipfile.ZipFile(target)

    def test_other_features_are_padded_with_silence_and_can_be_scaled(self):
        archive = self.cook(("extra_features", {"feature": "chroma (12 pitch classes)"}))
        data = np.load(io.BytesIO(archive.read("dataset.npz")))
        self.assertEqual(data["extras"].shape, (6, 12, 2 * RATE // 256 + 1))
        self.assertEqual(str(data["extras_name"]), "chroma (12 pitch classes)")
        short = int(np.flatnonzero(data["seconds"] < 1.5)[0])
        np.testing.assert_allclose(data["extras"][short, :, -1], 0, atol=1e-6)  # chroma of silence
        archive = self.cook(("extra_features", {"feature": "linear spectrogram (dB)"}), ("scale_features", {}))
        data = np.load(io.BytesIO(archive.read("dataset.npz")))
        self.assertEqual(data["extras"].shape[1], 513)
        self.assertEqual(data["extras_mean"].shape, (513,))
        full = (data["splits"] == "train") & (data["seconds"] > 1.5)  # padding is meant to sit far below
        self.assertAlmostEqual(float(data["extras"][full].mean()), 0, delta=0.5)

    def test_feature_table(self):
        archive = self.cook(("feature_table", {}))
        table = pd.read_csv(io.BytesIO(archive.read("features.csv")))
        self.assertEqual(len(table), 6)
        for column in ("file", "label", "split", "centroid_hz_mean", "mfcc12_std", "chroma_A", "tempo_bpm", "contrast6_mean"):
            self.assertIn(column, table.columns)
        self.assertFalse(table.drop(columns=["file", "label", "split"]).isna().any().any())
        self.assertNotIn("dataset.npz", archive.namelist())

    def test_every_extra_feature_has_a_steady_shape(self):
        for name, function in audio_features.EXTRA_FEATURES.items():
            long = function(tone(440, 1), RATE, 1024, 256, 20)
            silent = function(np.zeros(1024, np.float32), RATE, 1024, 256, 20)
            self.assertEqual(long.shape, (silent.shape[0], RATE // 256 + 1), name)
            self.assertTrue(np.isfinite(long).all(), name)
        self.assertEqual(audio_features.chroma(tone(440, 1), RATE).mean(axis=1).argmax(), 9)  # A
        clicks = np.zeros(4 * RATE, np.float32)
        clicks[::RATE // 2] = 1
        self.assertAlmostEqual(audio_features.summary_row(clicks, RATE)["tempo_bpm"], 120, delta=4)
        self.assertEqual(audio_features.summary_row(tone(440, 2), RATE)["tempo_bpm"], 0)


class DefaultTests(Base):
    def test_every_new_step_runs_on_its_defaults(self):
        clips = [self.make(voice(n), label="ab"[n % 2]) for n in range(4)]
        for name in ("remove_by_measure", "filter_more", "repair_audio", "shape_more", "augment_more"):
            settings = {p["name"]: p["default"] for p in audio_steps.STEPS[name][4]}
            kept, _ = run(clips, (name, settings))
            self.assertTrue(kept, name)


if __name__ == "__main__":
    unittest.main()
