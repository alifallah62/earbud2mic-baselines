# earbud2mic-baselines

Simulation and evaluation toolkit for **two-microphone earbud speech enhancement**:
scene rendering, classic beamformer baselines, component-wise
objective metrics, and a dataset generator for training neural enhancement models.

Only `numpy`, `scipy` and `matplotlib` are required.

```bash
pip install -r requirements.txt
python run_demo.py              # sanity checks, baseline comparison, WAV examples, beam patterns
python make_dataset.py --n 100  # small training/test set (synthetic speech, simulated rooms)
```

## What it does

- **Scene simulation:** target talker, interfering talker and coherent diffuse noise at
  controlled SIR/SNR, rendered through room impulse responses (built-in shoebox
  simulator, or external two-channel RIRs loaded from `.mat` files with fields `h`, `fs`).
- **Baselines:** reference mic, delay-and-sum, differential cardioid / hypercardioid /
  supercardioid (with a white-noise-gain floor), superdirective MVDR, and an oracle MVDR
  as an upper bound.
- **Metrics:** SI-SDR improvement plus separate ΔSIR, ΔSNR and target-distortion terms, so
  that interference suppression, noise suppression and target damage are reported
  separately rather than as one number.
- **Sanity checks:** measured vs. expected TDOA, diffuse-field coherence error,
  directivity index and white-noise gain per frequency.
- **Dataset generation:** paired mixture / reverberant-target examples for supervised
  training, with role swapping between talkers (`--swap-pairs`) and separate seeds for
  train and test splits.

## Conventions

- Head coordinates: x = look direction, y = left, z = up. 0° = front, +90° = left, 180° = behind.
- Default array: endfire front/back pair, 1.2 cm spacing; mic 0 (front) is the reference.
- Training label and metric reference: reverberant target at the reference mic.
- SIR and SNR are defined on the active speech level of the target at the reference mic.
  Sensor self-noise (default −30 dB) is always added.

## Example results (default run)

Room 5 × 4 × 2.7 m, RT60 0.35 s, talkers at 1.2 m, interferer 3 dB louder than the
target, SNR 5 dB. Values in dB: ΔSIR / ΔSNR / SI-SDR improvement, interferer + diffuse noise.

| method | 60° | 90° | 135° | 180° |
|---|---|---|---|---|
| delay-and-sum | 0.0 / 0.1 / 0.0 | 0.0 / 0.1 / 0.0 | 0.0 / 0.1 / 0.0 | 0.0 / 0.1 / 0.0 |
| cardioid | 0.8 / 0.1 / 0.5 | 1.7 / 0.1 / 1.2 | 2.5 / 0.1 / 1.7 | 2.8 / 0.1 / 1.9 |
| hypercardioid | 0.8 / 0.2 / 0.5 | 1.7 / 0.2 / 1.2 | 2.4 / 0.2 / 1.7 | 2.7 / 0.2 / 1.9 |
| superdirective MVDR | 0.8 / 0.2 / 0.5 | 1.7 / 0.2 / 1.1 | 2.4 / 0.2 / 1.7 | 2.7 / 0.2 / 1.9 |
| oracle MVDR (bound) | 2.5 / 2.5 / 2.1 | 4.6 / 2.7 / 3.6 | 6.7 / 2.7 / 4.8 | 7.8 / 2.6 / 5.5 |

Full tables for all conditions: [`examples/results.md`](examples/results.md).

Observations:

1. With 1.2 cm spacing, delay-and-sum has almost no directivity at speech frequencies
   (DI < 1 dB up to 4 kHz); the meaningful classic baseline is a differential or
   superdirective design.
2. An interferer at 60° is the hardest case: even the oracle gains only 2.5 dB SIR,
   so results should be reported per angle.
3. The talkers are beyond the critical distance of the room (~0.7 m), so the
   reverberant part of the target is attenuated like diffuse noise, limiting all
   fixed designs.
4. The 3–5 dB gap between fixed designs and the oracle is the headroom a learned or
   adaptive method has to close.
5. A broadside layout cannot separate front from back: for an interferer at 180° even
   the oracle gains only 0.3 dB (`--layout broadside`).

These numbers use synthetic speech and the built-in room simulator; they are a
pipeline check, not a benchmark.

## Real speech and noise

- Speech: Mini LibriSpeech (`train-clean-5` for training, `dev-clean-2` for testing).
  FLAC input needs `pip install soundfile`.
- Noise: MUSAN noise, or your own two-channel recordings. Stereo files are used as-is,
  keeping their real spatial relation; mono files are turned into coherent diffuse noise.
- Keep test talkers, rooms and noises disjoint from training (different `--seed` and folders).

## Files

| file | content |
|---|---|
| `earbud2mic/geometry.py` | array geometry, head-to-room transform, steering vectors, diffuse coherence matrix |
| `earbud2mic/coherence.py` | sinc-coherence imposition, coherence measurement, late-tail rebuild for incoherent RIR tails |
| `earbud2mic/rir.py` | RIR loading, RIR banks, shoebox simulator, TDOA measurement |
| `earbud2mic/scenes.py` | scene rendering, diffuse noise, SIR/SNR-controlled mixing, test conditions |
| `earbud2mic/beamformers.py` | reference, DAS, differential, superdirective and oracle MVDR beamformers |
| `earbud2mic/metrics.py` | SI-SDR and component-wise evaluation |
| `run_demo.py` | sanity checks, results tables, WAV examples, beam-pattern and DI/WNG plots |
| `make_dataset.py` | training/test dataset generation |

## Author

Ali Fallah — speech and audio research engineer (speech intelligibility, speech
enhancement, spatial audio). [LinkedIn](https://www.linkedin.com/in/ali-fallah-00b60a26/)

## License

MIT
