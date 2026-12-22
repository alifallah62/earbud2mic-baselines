# Two-mic baselines (endfire, 1.2 cm, RT60 0.35 s, SIR -3.0 dB, SNR 5.0 dB)

Reference = reverberant target at the front mic. Gains in dB; positive = better.

## Condition: clean

| method | ΔSNR / SI-SDRi / target SI-SDR |
|---|---|
| reference | 0.0 / -0.0 / 299.1 |
| das | 2.9 / -7.2 / 22.2 |
| cardioid | -4.9 / -13.7 / 15.9 |
| hypercardioid | -6.4 / -14.4 / 15.3 |
| supercardioid | -5.8 / -14.0 / 15.6 |
| superdirective | -6.4 / -14.5 / 15.2 |
| oracle_mvdr | 3.1 / -3.5 / 26.6 |

## Condition: noise

| method | ΔSNR / SI-SDRi / target SI-SDR |
|---|---|
| reference | 0.0 / 0.0 / 299.1 |
| das | 0.1 / -0.0 / 22.2 |
| cardioid | 0.1 / -0.3 / 15.9 |
| hypercardioid | 0.2 / -0.3 / 15.3 |
| supercardioid | 0.1 / -0.2 / 15.6 |
| superdirective | 0.2 / -0.3 / 15.2 |
| oracle_mvdr | 2.6 / 1.9 / 15.0 |

## Condition: interferer

| method | 60°: ΔSIR / ΔSNR / SI-SDRi | 90°: ΔSIR / ΔSNR / SI-SDRi | 135°: ΔSIR / ΔSNR / SI-SDRi | 180°: ΔSIR / ΔSNR / SI-SDRi |
|---|---|---|---|---|
| reference | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 |
| das | 0.0 / 2.9 / -0.0 | 0.0 / 2.9 / -0.0 | 0.0 / 2.9 / -0.0 | -0.0 / 2.9 / -0.0 |
| cardioid | 0.8 / -4.9 / 0.6 | 1.7 / -4.9 / 1.4 | 2.5 / -4.9 / 2.2 | 2.8 / -4.9 / 2.5 |
| hypercardioid | 0.8 / -6.4 / 0.6 | 1.7 / -6.4 / 1.4 | 2.4 / -6.4 / 2.2 | 2.7 / -6.4 / 2.4 |
| supercardioid | 0.8 / -5.8 / 0.6 | 1.7 / -5.8 / 1.4 | 2.4 / -5.8 / 2.2 | 2.7 / -5.8 / 2.5 |
| superdirective | 0.8 / -6.4 / 0.6 | 1.7 / -6.4 / 1.4 | 2.4 / -6.4 / 2.1 | 2.7 / -6.4 / 2.4 |
| oracle_mvdr | 2.5 / -8.5 / 2.1 | 4.7 / -9.4 / 3.9 | 6.7 / -9.5 / 5.5 | 7.8 / -9.3 / 6.6 |

## Condition: both

| method | 60°: ΔSIR / ΔSNR / SI-SDRi | 90°: ΔSIR / ΔSNR / SI-SDRi | 135°: ΔSIR / ΔSNR / SI-SDRi | 180°: ΔSIR / ΔSNR / SI-SDRi |
|---|---|---|---|---|
| reference | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / -0.0 | 0.0 / 0.0 / -0.0 |
| das | 0.0 / 0.1 / 0.0 | 0.0 / 0.1 / -0.0 | 0.0 / 0.1 / -0.0 | -0.0 / 0.1 / -0.0 |
| cardioid | 0.8 / 0.1 / 0.5 | 1.7 / 0.1 / 1.2 | 2.5 / 0.1 / 1.7 | 2.8 / 0.1 / 1.9 |
| hypercardioid | 0.8 / 0.2 / 0.5 | 1.7 / 0.2 / 1.2 | 2.4 / 0.2 / 1.7 | 2.7 / 0.2 / 1.9 |
| supercardioid | 0.8 / 0.1 / 0.5 | 1.7 / 0.1 / 1.2 | 2.4 / 0.1 / 1.7 | 2.7 / 0.1 / 1.9 |
| superdirective | 0.8 / 0.2 / 0.5 | 1.7 / 0.2 / 1.1 | 2.4 / 0.2 / 1.7 | 2.7 / 0.2 / 1.9 |
| oracle_mvdr | 2.5 / 2.5 / 2.1 | 4.6 / 2.7 / 3.6 | 6.7 / 2.7 / 4.8 | 7.8 / 2.6 / 5.5 |
