import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import soundfile

from engine import audio, audio_features, audio_steps
from engine.audio_core import Clip, fingerprint, low_rate_signal, measure_all, read, waveform_similarity
from engine.audio_export import export
from ui.app import app

RATE = 16000


def voice(seed, seconds=2.0, rate=RATE, pitch=300):
    """Something speech-like that differs from seed to seed: a wobbling tone in a bit of noise."""
    random = np.random.default_rng(seed)
    t = np.arange(int(seconds * rate)) / rate
    envelope = np.clip(np.sin(2 * np.pi * random.uniform(0.5, 2) * t + random.uniform(0, 6)) + 0.3, 0, 1)
    tone = np.sin(2 * np.pi * (pitch + random.uniform(0, 300)) * t)
    hiss = random.normal(size=len(t)) * (random.random() + 0.2)
    return (0.4 * envelope * tone + 0.15 * envelope * hiss + 0.002 * random.normal(size=len(t))).astype(np.float32)


def tone(frequency, seconds=1.0, rate=RATE, level=0.3):
    t = np.arange(int(seconds * rate)) / rate
    return (level * np.sin(2 * np.pi * frequency * t)).astype(np.float32)


def write(root, name, samples, rate=RATE, **options):
    path = Path(root) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    soundfile.write(path, samples, rate, **options)
    return path


def clip(path, label="", split="", where=None):
    return Clip(Path(path), Path(path).name, label, split, where=where or Path(path).name)


def dominant(samples, rate):
    spectrum = np.abs(np.fft.rfft(samples * np.hanning(len(samples))))
    return np.fft.rfftfreq(len(samples), 1 / rate)[spectrum.argmax()]


def level(samples):
    return 20 * np.log10(np.sqrt(np.mean(np.square(samples, dtype=np.float64))) + 1e-12)


def run(clips, *steps, **options):
    kept, removed, report = audio.clean(clips, list(steps), options)
    return kept, removed


class ScanTests(unittest.TestCase):
    def test_folders_give_classes_and_splits(self):
        with tempfile.TemporaryDirectory() as folder:
            write(folder, "train/cat/a.wav", voice(1))
            write(folder, "train/dog/b.wav", voice(2))
            write(folder, "test/cat/c.wav", voice(3))
            write(folder, "audio/train/dog/d.flac", voice(4))
            write(folder, ".hidden/e.wav", voice(5))
            write(folder, "__MACOSX/train/cat/f.wav", voice(6))
            clips, bad, warnings = audio.scan(folder)
        found = {(c.name, c.label, c.split) for c in clips}
        self.assertEqual(found, {("a.wav", "cat", "train"), ("b.wav", "dog", "train"), ("c.wav", "cat", "test"),
                                 ("d.flac", "dog", "train")})
        self.assertEqual((bad, warnings), ([], []))

    def test_one_folder_holding_everything_is_not_a_class(self):
        with tempfile.TemporaryDirectory() as folder:
            for n in range(3):
                write(folder, f"recordings_2024/{n}.wav", voice(n))
            clips, _, _ = audio.scan(folder)
        self.assertEqual({c.label for c in clips}, {""})

    def test_unreadable_files_are_reported_without_their_location(self):
        with tempfile.TemporaryDirectory() as folder:
            write(folder, "a.wav", voice(1))
            (Path(folder) / "broken.wav").write_bytes(b"not audio at all")
            (Path(folder) / "voice.m4a").write_bytes(b"\x00" * 64)
            with mock.patch("engine.audio_core.shutil.which", return_value=None):  # as on a computer without FFmpeg
                clips, bad, warnings = audio.scan(folder)
        self.assertEqual([c.name for c in clips], ["a.wav"])
        self.assertEqual(sorted(c.name for c, _ in bad), ["broken.wav", "voice.m4a"])
        self.assertFalse(any(folder in reason for _, reason in bad), bad)
        reasons = dict((c.name, reason) for c, reason in bad)
        self.assertIn("brew install ffmpeg", reasons["voice.m4a"])
        self.assertEqual(len(warnings), 1)
        self.assertIn(".m4a", warnings[0])

    def test_nothing_to_load(self):
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(ValueError):
            audio.scan(folder)

    def test_summary(self):
        with tempfile.TemporaryDirectory() as folder:
            write(folder, "a/x.wav", voice(1, 2))
            write(folder, "b/y.wav", voice(2, 4, rate=8000), rate=8000)
            clips, _, _ = audio.scan(folder)
        found = audio.summarize(clips)
        self.assertEqual((found["clips"], found["classes"], found["rates"], found["median_seconds"]),
                         (2, {"a": 1, "b": 1}, 2, 3.0))


class MeasureTests(unittest.TestCase):
    def measured(self, folder, samples, **options):
        item = clip(write(folder, "x.wav", samples, **options))
        self.assertEqual(measure_all([item]), [])
        return item.metrics

    def test_levels(self):
        with tempfile.TemporaryDirectory() as folder:
            loud = self.measured(folder, tone(440, level=0.5))
            silent = self.measured(folder, np.zeros(RATE, dtype=np.float32))
            clipped = self.measured(folder, np.clip(tone(440, level=2.0), -1, 1))
            gap = self.measured(folder, np.concatenate([np.zeros(RATE * 3, dtype=np.float32), tone(440)]))
        self.assertAlmostEqual(loud["peak_db"], -6.0, delta=0.2)
        self.assertLess(silent["peak_db"], -90)
        self.assertGreater(clipped["clipped_ratio"], 0.2)
        self.assertEqual(loud["clipped_ratio"], 0)
        self.assertAlmostEqual(gap["silent_ratio"], 0.75, delta=0.05)

    def test_fingerprints_survive_re_encoding_and_volume_but_not_a_different_sound(self):
        with tempfile.TemporaryDirectory() as folder:
            original = voice(5, 3)
            copies = {kind: read(write(folder, f"c.{kind}", original, **({"format": "MP3"} if kind == "mp3" else {})))[0]
                      for kind in ("flac", "mp3")}
        base = fingerprint(original, RATE)
        for kind, samples in copies.items():
            self.assertLess((fingerprint(samples, RATE) != base).mean(), 0.15, kind)
        self.assertEqual((fingerprint(original * 0.3, RATE) != base).mean(), 0)
        others = [(fingerprint(voice(seed, 3), RATE) != base).mean() for seed in range(20, 30)]
        self.assertGreater(min(others), 0.25)


class RemovalTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

    def make(self, name, samples, label="", split="", **options):
        return clip(write(self.folder.name, name, samples, **options), label, split, where=name)

    def test_duration_silence_and_distortion(self):
        clips = [self.make("ok.wav", voice(1, 2)), self.make("short.wav", voice(2, 0.2)),
                 self.make("long.wav", voice(3, 12)), self.make("silent.wav", np.zeros(RATE, dtype=np.float32)),
                 self.make("sparse.wav", np.concatenate([np.zeros(RATE * 5, dtype=np.float32), tone(300, 0.5)])),
                 self.make("loud.wav", np.clip(tone(300, level=3.0), -1, 1))]
        names = lambda kept: sorted(c.name for c in kept)
        self.assertEqual(names(run(clips, ("too_short", {"seconds": 0.5}))[0]), sorted(c.name for c in clips if c.name != "short.wav"))
        self.assertNotIn("long.wav", names(run(clips, ("too_long", {"seconds": 10}))[0]))
        self.assertNotIn("silent.wav", names(run(clips, ("remove_silent", {"level": -60}))[0]))
        kept, removed = run(clips, ("mostly_silence", {"percent": 80}))
        self.assertEqual(sorted(c.name for c, _ in removed), ["silent.wav", "sparse.wav"])
        self.assertEqual([c.name for c, _ in run(clips, ("clipped", {"percent": 0.5}))[1]], ["loud.wav"])

    def test_exact_and_near_duplicates_keep_the_labelled_copy(self):
        base = voice(7, 3)
        clips = [self.make("a_unlabelled.wav", base), self.make("b_labelled.wav", base, "cat"),
                 self.make("c_flac.flac", base, "cat"), self.make("d_mp3.mp3", base, "cat", format="MP3"),
                 self.make("e_other.wav", voice(8, 3), "dog")]
        kept, removed = run(clips, ("exact_duplicates", {}))
        self.assertEqual([c.name for c, _ in removed], ["a_unlabelled.wav"])
        self.assertIn("b_labelled.wav", removed[0][1])
        kept, removed = run(clips, ("near_duplicates", {"percent": 15}))
        self.assertEqual(sorted(c.name for c in kept), ["b_labelled.wav", "e_other.wav"])

    def test_a_fingerprint_match_is_confirmed_on_the_waveform(self):
        """Two different short knocks in silence look alike to the fingerprint but are not the same recording."""
        def knock(seed):
            random = np.random.default_rng(seed)
            hit = random.normal(size=1600) * np.exp(-np.arange(1600) / 300)
            return np.concatenate([hit, np.zeros(RATE * 3)]).astype(np.float32) * 0.5

        clips = [self.make("knock1.wav", knock(1), "a"), self.make("knock2.wav", knock(2), "a"), self.make("knock1_again.wav", knock(1) * 0.7, "a")]
        measure_all(clips)
        clips[1].metrics["bits"] = clips[0].metrics["bits"].copy()  # make the fingerprints agree
        kept, removed = run(clips, ("near_duplicates", {"percent": 15}))
        self.assertEqual([c.name for c, _ in removed], ["knock1_again.wav"])  # but only the true copy goes
        first, second = (low_rate_signal(*c.render()) for c in clips[:2])
        self.assertLess(waveform_similarity(first, second), 0.3)
        self.assertGreater(waveform_similarity(first, np.roll(first, 700)), 0.95)  # a late start is still the same recording

    def test_the_same_recording_in_two_classes(self):
        base = voice(9)
        clips = [self.make("a.wav", base, "cat"), self.make("b.wav", base, "dog"), self.make("c.wav", voice(10), "cat")]
        kept, removed = run(clips, ("conflicting_labels", {}))
        self.assertEqual([c.name for c in kept], ["c.wav"])
        self.assertEqual(len(removed), 2)

    def test_train_test_overlap_keeps_the_test_copy(self):
        base = voice(11)
        clips = [self.make("tr.wav", base, "cat", "train"), self.make("te.wav", base, "cat", "test"),
                 self.make("other.wav", voice(12), "cat", "train")]
        kept, removed = run(clips, ("cross_split_duplicates", {"percent": 5}))
        self.assertEqual([c.name for c, _ in removed], ["tr.wav"])

    def test_classes(self):
        clips = [self.make(f"{n}.wav", voice(n), label) for n, label in enumerate(["a", "a", "a", "b", "", "c|a"])]
        kept, removed = run(clips, ("drop_small_classes", {"minimum": 2}))
        self.assertEqual(sorted((c.name, c.label) for c in kept), [("0.wav", "a"), ("1.wav", "a"), ("2.wav", "a"),
                                                                  ("4.wav", ""), ("5.wav", "a")])
        kept, removed = run(clips, ("rename_classes", {"mapping": "b => a\nc =>"}))
        self.assertEqual(sorted(c.label for c in kept), ["", "a", "a", "a", "a", "a"])
        self.assertEqual(len(run(clips, ("remove_unlabelled", {}))[0]), 5)
        with self.assertRaises(ValueError):
            run(clips[4:5], ("remove_unlabelled", {}))


class FixTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

    def apply(self, samples, *steps, rate=RATE):
        item = clip(write(self.folder.name, "x.wav", samples, rate=rate))
        kept, _ = run([item], *steps)
        return kept[0].render()

    def test_mono_and_resample(self):
        stereo = np.stack([tone(440), tone(880)], axis=1)
        samples, rate = self.apply(stereo, ("to_mono", {}), ("resample", {"rate": 8000}))
        self.assertEqual((samples.ndim, rate, len(samples)), (1, 8000, 8000))
        self.assertAlmostEqual(dominant(self.apply(tone(440, rate=44100), ("resample", {"rate": 16000}), rate=44100)[0], 16000), 440, delta=3)

    def test_filters(self):
        mixed = tone(30, level=0.3) + tone(1000, level=0.3)
        samples, _ = self.apply(mixed, ("highpass", {"cutoff": 80}))
        spectrum = np.abs(np.fft.rfft(samples))
        self.assertLess(spectrum[30], spectrum[1000] * 0.05)
        hummed = tone(50, level=0.2) + tone(1000, level=0.2)
        cleaned, _ = self.apply(hummed, ("remove_hum", {"mains": "50"}))
        before, after = np.abs(np.fft.rfft(hummed)), np.abs(np.fft.rfft(cleaned))
        self.assertLess(after[50], before[50] * 0.15)
        self.assertGreater(after[1000], before[1000] * 0.9)

    def test_noise_reduction_lowers_the_noise_between_sounds(self):
        random = np.random.default_rng(0)
        hiss = (random.normal(size=RATE * 3) * 0.03).astype(np.float32)
        sound = np.concatenate([np.zeros(RATE, dtype=np.float32), tone(1000, 1.0, level=0.4), np.zeros(RATE, dtype=np.float32)])
        samples, _ = self.apply(sound + hiss, ("reduce_noise", {"strength": 1.5}))
        self.assertLess(level(samples[:RATE]), level((sound + hiss)[:RATE]) - 6)
        self.assertGreater(level(samples[RATE:2 * RATE]), level(sound[RATE:2 * RATE]) - 3)
        self.assertEqual(len(samples), len(sound))

    def test_trim_silence_and_fixed_length(self):
        padded = np.concatenate([np.zeros(RATE, dtype=np.float32), tone(500, 1.0), np.zeros(RATE * 2, dtype=np.float32)])
        samples, _ = self.apply(padded, ("trim_silence", {"top_db": 40, "margin_ms": 50}))
        self.assertAlmostEqual(len(samples) / RATE, 1.1, delta=0.06)
        for keep in ("start", "middle"):
            self.assertEqual(len(self.apply(tone(500, 3.0), ("fix_length", {"seconds": 2, "keep": keep}))[0]), 2 * RATE)
            self.assertEqual(len(self.apply(tone(500, 0.5), ("fix_length", {"seconds": 2, "keep": keep}))[0]), 2 * RATE)
        self.assertEqual(self.apply(tone(500, 3.0), ("fix_length", {"seconds": 1, "keep": "middle"}))[0].shape, (RATE,))

    def test_loudness_and_peak(self):
        quiet = voice(1, 4) * 0.1
        loud = voice(2, 4) * 1.5
        loud = np.clip(loud, -1, 1)
        levels = [level(self.apply(x, ("normalise_loudness", {"target": -23}))[0]) for x in (quiet, loud)]
        self.assertLess(abs(levels[0] - levels[1]), 3.0)
        peak = np.abs(self.apply(voice(3, 2), ("normalise_peak", {"level": -3}))[0]).max()
        self.assertAlmostEqual(20 * np.log10(peak), -3, delta=0.3)
        self.assertEqual(np.abs(self.apply(np.zeros(RATE, dtype=np.float32), ("normalise_loudness", {}), ("normalise_peak", {}))[0]).max(), 0)

    def test_cut_into_pieces(self):
        item = clip(write(self.folder.name, "long.wav", voice(1, 11)), "cat")
        kept, _ = run([item], ("cut_clips", {"seconds": 4, "overlap": 0, "minimum": 1.5}))
        self.assertEqual([round(len(c.render()[0]) / RATE, 1) for c in kept], [4.0, 4.0, 3.0])
        self.assertEqual({c.recording() for c in kept}, {"long.wav"})
        self.assertEqual([c.name for c in kept], ["long_part001.wav", "long_part002.wav", "long_part003.wav"])
        kept, _ = run([item], ("cut_clips", {"seconds": 4, "overlap": 2, "minimum": 1}))
        self.assertEqual([round(len(c.render()[0]) / RATE, 1) for c in kept], [4.0, 4.0, 4.0, 4.0, 3.0])
        short = clip(write(self.folder.name, "short.wav", voice(1, 3)))
        self.assertEqual([c.name for c in run([short], ("cut_clips", {"seconds": 4, "overlap": 0, "minimum": 1}))[0]], ["short.wav"])


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

    def test_pieces_of_a_recording_stay_in_one_split(self):
        clips = [clip(write(self.folder.name, f"{label}{n}.wav", voice(n + (30 if label == "b" else 0), 9)), label)
                 for label in "ab" for n in range(8)]
        kept, _ = run(clips, ("cut_clips", {"seconds": 3, "overlap": 0, "minimum": 1}), ("split", {"validation": 15, "test": 15}))
        homes = {}
        for c in kept:
            homes.setdefault(c.recording(), set()).add(c.split)
        self.assertTrue(all(len(v) == 1 for v in homes.values()), homes)
        self.assertEqual({c.split for c in kept}, {"train", "validation", "test"})
        share = sum(c.split == "test" for c in kept) / len(kept)
        self.assertAlmostEqual(share, 0.15, delta=0.1)

    def test_balance_only_touches_training_clips(self):
        clips = [clip(write(self.folder.name, f"a{n}.wav", voice(n)), "a", "train") for n in range(6)]
        clips += [clip(write(self.folder.name, f"b{n}.wav", voice(n + 50)), "b", "train") for n in range(2)]
        clips += [clip(write(self.folder.name, f"t{n}.wav", voice(n + 90)), "a", "test") for n in range(3)]
        kept, removed = run(clips, ("balance", {}))
        self.assertEqual((sum(c.label == "a" and c.split == "train" for c in kept), sum(c.label == "a" and c.split == "test" for c in kept)), (2, 3))
        self.assertEqual(len(removed), 4)

    def test_augmentation_copies_training_clips_only_and_is_repeatable(self):
        clips = [clip(write(self.folder.name, "tr.wav", voice(1)), "a", "train"), clip(write(self.folder.name, "te.wav", voice(2)), "a", "test")]
        steps = [("augment_noise", {"snr": 20}), ("augment_gain", {"db": 6}), ("augment_shift", {"percent": 20})]
        kept, _ = run(clips, *steps)
        self.assertEqual(sorted(c.name for c in kept), ["te.wav", "tr.wav", "tr_gain.wav", "tr_noise.wav", "tr_shift.wav"])
        self.assertTrue(all(c.split == "train" and c.augmented for c in kept if c.name not in ("tr.wav", "te.wav")))
        again, _ = run(clips, *steps)
        for first, second in zip(kept, again):
            np.testing.assert_array_equal(first.render()[0], second.render()[0])
        noisy = next(c for c in kept if c.name == "tr_noise.wav").render()[0]
        self.assertFalse(np.array_equal(noisy, kept[0].render()[0]))

    def test_every_augmentation_changes_the_sound_sensibly(self):
        source = clip(write(self.folder.name, "a.wav", tone(500, 2.0)), "a", "train")
        for name, params in [("augment_speed", {"percent": 20}), ("augment_stretch", {"percent": 20}),
                             ("augment_pitch", {"semitones": 3}), ("augment_reverb", {"amount": 40})]:
            kept, _ = run([source], (name, params))
            samples, rate = kept[1].render()
            self.assertTrue(np.isfinite(samples).all() and np.abs(samples).max() <= 1.0, name)
            self.assertFalse(np.allclose(samples[:RATE], kept[0].render()[0][:RATE]), name)
        stretched = audio_steps.time_stretch(tone(500, 2.0), 1.25)
        self.assertAlmostEqual(len(stretched) / RATE, 2.0 / 1.25, delta=0.1)
        self.assertAlmostEqual(dominant(stretched[2000:-2000], RATE), 500, delta=15)  # faster, same pitch
        speeded, _ = run([source], ("augment_speed", {"percent": 20}))
        samples, _ = speeded[1].render()
        factor = 2.0 * RATE / len(samples)
        self.assertAlmostEqual(dominant(samples, RATE), 500 * factor, delta=12)  # faster and higher
        pitched = run([source], ("augment_pitch", {"semitones": 4}))[0][1].render()[0]
        self.assertEqual(len(pitched), 2 * RATE)
        self.assertGreater(abs(dominant(pitched[2000:-2000], RATE) - 500), 40)


class FeatureTests(unittest.TestCase):
    def test_shapes_and_where_a_tone_shows_up(self):
        mel = audio_features.log_mel(tone(1000, 1.0), RATE, bands=40, window=512, hop=160)
        self.assertEqual(mel.shape, (40, 1 + RATE // 160))
        low = audio_features.log_mel(tone(200, 1.0), RATE, bands=40, window=512, hop=160)
        self.assertGreater(mel.mean(axis=1).argmax(), low.mean(axis=1).argmax())
        self.assertEqual(audio_features.mfcc(tone(1000), RATE, coefficients=13).shape[0], 13)
        self.assertEqual(audio_features.log_mel(tone(1000, 0.01), RATE).shape[0], 64)  # shorter than a window
        with self.assertRaises(ValueError):
            audio_features.mfcc(tone(1000), RATE, coefficients=80)


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

    def cook(self, *steps, count=12, seconds=2):
        clips = [clip(write(self.folder.name, f"{label}/{label}{n}.wav", voice(n + (40 if label == "b" else 0), seconds + n % 2 * 0.5)),
                      label, where=f"{label}/{label}{n}.wav") for label in "ab" for n in range(count // 2)]
        options = {}
        kept, removed, _ = audio.clean(clips, list(steps), options)
        target = Path(self.folder.name) / "out.zip"
        table = export(kept, removed, target, options)
        return kept, table, zipfile.ZipFile(target)

    def test_zip_layout_and_manifest(self):
        kept, table, archive = self.cook(("to_mono", {}), ("split", {"validation": 20, "test": 20}))
        names = archive.namelist()
        self.assertIn("manifest.csv", names)
        self.assertIn("removed.csv", names)
        self.assertEqual(json.loads(archive.read("classes.json")), ["a", "b"])
        files = [n for n in names if n.startswith("audio/")]
        self.assertEqual(len(files), len(kept))
        self.assertTrue(all(n.split("/")[1] in ("train", "validation", "test") and n.split("/")[2] in "ab" for n in files))
        first = soundfile.read(io.BytesIO(archive.read(files[0])))
        self.assertEqual(first[1], RATE)
        manifest = pd.read_csv(io.BytesIO(archive.read("manifest.csv")))
        self.assertEqual(sorted(manifest["file"]), sorted(files))
        self.assertEqual(set(manifest.columns), {"file", "label", "split", "seconds", "sample_rate", "channels", "loudness_db",
                                                 "peak_db", "silence_percent", "augmented", "source"})

    def test_arrays_are_padded_scaled_on_training_clips_and_labelled(self):
        kept, _, archive = self.cook(("to_mono", {}), ("split", {"validation": 20, "test": 20}),
                                     ("mel_spectrograms", {"bands": 24, "window": 512, "hop": 128}),
                                     ("mfcc_features", {"coefficients": 10}), ("waveform_arrays", {}), ("scale_features", {}))
        data = np.load(io.BytesIO(archive.read("dataset.npz")))
        longest = round(2.5 * RATE)
        self.assertEqual(data["mels"].shape, (len(kept), 24, longest // 128 + 1))
        self.assertEqual(data["mfccs"].shape, (len(kept), 10, longest // 128 + 1))
        self.assertEqual(data["waveforms"].shape, (len(kept), longest))
        self.assertEqual(list(data["classes"]), ["a", "b"])
        self.assertEqual(set(data["labels"]), {0, 1})
        self.assertEqual(sorted(set(data["splits"])), ["test", "train", "validation"])
        self.assertAlmostEqual(float(data["seconds"].max()), 2.5, places=2)
        train = data["splits"] == "train"
        # Per-band statistics were measured on training clips, over their real frames only.
        real = [data["mels"][i][:, :int(round(data["seconds"][i] * RATE)) // 128 + 1] for i in np.flatnonzero(train)]
        stacked = np.concatenate(real, axis=1)
        np.testing.assert_allclose(stacked.mean(axis=1), 0, atol=1e-3)
        np.testing.assert_allclose(stacked.std(axis=1), 1, atol=1e-2)
        self.assertEqual(data["mels_mean"].shape, (24,))

    def test_flac_hdf5_and_parts(self):
        _, _, archive = self.cook(("to_mono", {}), ("mel_spectrograms", {"bands": 16, "window": 256, "hop": 128}),
                                  ("flac_files", {}), ("hdf5_file", {}), ("split_files", {"megabytes": 1}), count=4)
        names = archive.namelist()
        self.assertTrue(all(n.endswith(".flac") for n in names if n.startswith("audio/")))
        self.assertIn("dataset.h5", names)
        import h5py
        with h5py.File(io.BytesIO(archive.read("dataset.h5"))) as file:
            self.assertEqual(file["mels"].shape[1], 16)
        _, _, parts = self.cook(("to_mono", {}), ("mel_spectrograms", {"bands": 64, "window": 1024, "hop": 64}),
                                ("split_files", {"megabytes": 1}), count=12)
        self.assertGreater(len([n for n in parts.namelist() if n.startswith("dataset_part")]), 1)

    def test_clear_errors(self):
        with self.assertRaisesRegex(ValueError, "one sample rate"):
            clips = [clip(write(self.folder.name, "a.wav", voice(1), rate=16000)), clip(write(self.folder.name, "b.wav", voice(2), rate=8000))]
            options = {}
            kept, removed, _ = audio.clean(clips, [("mel_spectrograms", {"bands": 16, "window": 256, "hop": 128})], options)
            export(kept, removed, Path(self.folder.name) / "o.zip", options)
        with self.assertRaisesRegex(ValueError, "No clips are left"):
            export([], [], Path(self.folder.name) / "o.zip")
        with self.assertRaisesRegex(ValueError, "failed"):
            audio.clean([clip(write(self.folder.name, "c.wav", voice(1)))], [("resample", {"rate": 5})])
        with self.assertRaisesRegex(ValueError, "Unknown audio step"):
            audio.clean([], [("nonsense", {})])
        with self.assertRaisesRegex(ValueError, "Scale features"):
            options = {"scale": True}
            export([self.measured()], [], Path(self.folder.name) / "o.zip", options)

    def measured(self):
        item = clip(write(self.folder.name, "m.wav", voice(1)))
        measure_all([item])
        return item

    def test_pieces_with_the_same_name_do_not_overwrite_each_other(self):
        clips = [clip(write(self.folder.name, "one/a.wav", voice(1)), "x"), clip(write(self.folder.name, "two/a.wav", voice(2)), "x")]
        measure_all(clips)
        target = Path(self.folder.name) / "o.zip"
        export(clips, [], target)
        self.assertEqual(len([n for n in zipfile.ZipFile(target).namelist() if n.startswith("audio/")]), 2)


class ApiTests(unittest.TestCase):
    HEADERS = {"X-Data-Kitchen": "1"}

    def post(self, path, data, status=200):
        response = app.test_client().post(path, data=data, headers=self.HEADERS, content_type="multipart/form-data")
        self.assertEqual(response.status_code, status, response.data[:300])
        return response

    def upload(self, folder):
        files = [(io.BytesIO(f.read_bytes()), f.relative_to(folder).as_posix())
                 for f in sorted(Path(folder).rglob("*")) if f.is_file()]
        return self.post("/api/inspect", {"kind": "audio", "file": files}).get_json()

    def test_the_page_offers_audio_steps(self):
        page = app.test_client().get("/").get_data(as_text=True)
        for name in ("reduce_noise", "mel_spectrograms", "near_duplicates", "augment_pitch"):
            self.assertIn(f'data-name="{name}"', page)
        self.assertEqual(len(audio_steps.STEPS), 45)

    def test_load_label_cook_download_and_recipe(self):
        with tempfile.TemporaryDirectory() as folder:
            for n in range(6):
                write(folder, f"clips/s{n}.wav", voice(n, 2 + n % 2))
            write(folder, "clips/dup.wav", voice(0, 2))
            pd.DataFrame({"filename": [f"s{n}.wav" for n in range(6)], "category": list("aabbab"),
                          "other": [1] * 6}).to_csv(Path(folder) / "meta.csv", index=False)
            body = self.upload(folder)
        self.assertEqual((body["kind"], body["labels_from"], body["summary"]["clips"], body["summary"]["classes"]),
                         ("audio", "meta.csv", 7, {"(no label)": 1, "a": 3, "b": 3}))
        self.assertIn(["fix_length", {"seconds": 2.0}], body["suggested"])

        steps = json.dumps([["remove_unlabelled", {}], ["to_mono", {}], ["resample", {"rate": 8000}],
                            ["mel_spectrograms", {"bands": 20, "window": 256, "hop": 128}], ["flac_files", {}]])
        cooked = self.post("/api/audio/process", {"id": body["id"], "steps": steps}).get_json()
        self.assertEqual((cooked["after"]["clips"], cooked["after"]["rates"], cooked["removed_count"], cooked["format"],
                          cooked["arrays"]), (6, 1, 1, "FLAC", ["dataset.npz"]))
        self.assertTrue(cooked["cleaned"][0]["src"].startswith("data:audio/wav;base64,"))
        self.assertEqual(len(cooked["cleaned"][0]["peaks"]), 100)
        self.assertEqual(cooked["removed"][0]["caption"], "No label")

        recipe = json.loads(self.post("/api/recipe", {"id": body["id"]}).data)
        self.assertEqual((recipe["kind"], [s["name"] for s in recipe["steps"]]),
                         ("audio", ["remove_unlabelled", "to_mono", "resample", "mel_spectrograms", "flac_files"]))
        archive = zipfile.ZipFile(io.BytesIO(self.post("/api/download", {"id": body["id"]}).data))
        self.assertIn("dataset.npz", archive.namelist())
        self.assertEqual(len([n for n in archive.namelist() if n.endswith(".flac")]), 6)

        again = self.post("/api/audio/process", {"id": body["id"], "steps": json.dumps([["exact_duplicates", {}]])}).get_json()
        self.assertEqual(again["after"]["clips"], 6)  # the recipe can be changed and cooked again

    def test_labels_from_another_file_and_errors(self):
        with tempfile.TemporaryDirectory() as folder:
            for n in range(4):
                write(folder, f"s{n}.wav", voice(n))
            body = self.upload(folder)
        self.assertEqual(body["summary"]["classes"], {"(no label)": 4})
        sent = self.post("/api/audio/labels", {"id": body["id"], "file": (io.BytesIO(b"file,label\ns0.wav,x\ns1.wav,y\n"), "mine.csv")}).get_json()
        self.assertEqual((sent["labelled"], sent["summary"]["classes"]), (2, {"(no label)": 2, "x": 1, "y": 1}))
        self.post("/api/audio/labels", {"id": body["id"], "file": (io.BytesIO(b"city\nOslo\n"), "no.csv")}, status=400)
        failed = self.post("/api/audio/process", {"id": body["id"], "steps": json.dumps([["resample", {"rate": 3}]])}, status=400)
        self.assertIn("Resample failed", failed.get_json()["error"])
        self.post("/api/images/process", {"id": body["id"], "steps": "[]"}, status=410)  # not an image session

    def test_fold_folders_are_not_classes_and_names_beat_numbers(self):
        with tempfile.TemporaryDirectory() as folder:
            rows = []
            for fold in (1, 2):
                for n in range(4):
                    write(folder, f"audio-fold-{fold}/c{fold}{n}.wav", voice(fold * 10 + n))
                    rows.append({"filename": f"c{fold}{n}.wav", "fold": fold, "target": n % 2, "category": ["dog", "cat"][n % 2]})
            pd.DataFrame(rows).to_csv(Path(folder) / "meta.csv", index=False)
            body = self.upload(folder)
        self.assertEqual((body["labels_from"], body["summary"]["classes"]), ("meta.csv", {"cat": 4, "dog": 4}))
        self.assertEqual(body["label_tables"][0]["label_columns"], ["category"])

    def test_the_manifest_can_be_stored_in_mongodb(self):
        import bson
        from data_store.mongo_connection import to_records

        with tempfile.TemporaryDirectory() as folder:
            clips = [clip(write(folder, f"{n}.wav", voice(n)), "x", where=f"{n}.wav") for n in range(3)]
            kept, removed, _ = audio.clean(clips, [("augment_noise", {"snr": 20})])
            table = export(kept, removed, Path(folder) / "o.zip")
        records = to_records(table)
        self.assertEqual(len(records), 6)
        bson.encode(records[0])
        self.assertIn(True, [r["augmented"] for r in records])

    def test_nothing_to_load_is_a_clear_error(self):
        response = self.post("/api/inspect", {"kind": "audio", "file": (io.BytesIO(b"a,b\n1,2\n"), "t.csv")}, status=400)
        self.assertIn("no audio", response.get_json()["error"])


if __name__ == "__main__":
    unittest.main()
