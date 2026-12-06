# neurobrix-rtx4070-benchmark

Independent power and latency measurements of [NeuroBrix](https://github.com/NeuroBrix/neurobrix) on an RTX 4070 12 GB.

**Community measurement, not an official NeuroBrix result.** It was made by one user on one machine; treat it as a data point, not as a benchmark of the project.

## Setup

| | |
|---|---|
| NeuroBrix | 0.7.10 (nbxtensor 0.1.16) |
| Engine | `compiled` (PyTorch engine, the Windows default); `triton-windows` 3.8.0.post29 installed |
| PyTorch | 2.14.0+cu132 |
| OS / Python | Windows (Spanish locale), Python 3.11.9 |
| GPU | NVIDIA GeForce RTX 4070 12 GB, driver 610.88 (power limit 200 W) |
| CPU / RAM | Ryzen 9 7900X, 64 GB |
| Models | `Efficient-Large-Model/Sana_1600M_1024px_MultiLing_diffusers` (image), `TinyLlama/TinyLlama-1.1B-Chat-v1.0` (text) |

## Results

Per session: 1 warm-up lap (model load, discarded) followed by 30 measured laps. Three sessions, started about 20 minutes apart (11:03, 11:25 and 11:46 local time).

**Sana, 1024x1024, 20 steps, one image per lap**

| Session | s / image | Mean power | Peak (mean of laps) | Wh / image | GPU util. | Max VRAM | Max temp |
|---|---|---|---|---|---|---|---|
| 1 | 5.71 | 118.2 W | 197.3 W | 0.187 | 65.5 % | 11.75 GB | 71 C |
| 2 | 5.66 | 118.8 W | 197.3 W | 0.187 | 66.2 % | 11.57 GB | 68 C |
| 3 | 5.69 | 119.8 W | 196.8 W | 0.189 | 67.4 % | 11.60 GB | 67 C |

Session 1 excludes lap 29 (47.5 s, 0.998 Wh, 75.7 W mean): cause unknown (the GPU was slowed during that lap). It is kept in `data/session1/vueltas.csv`. With it, the session 1 mean is 7.10 s and 0.214 Wh, with a 69 % standard deviation, which does not reflect the other 29 laps.

**TinyLlama 1.1B, up to 512 tokens, temperature 0.8**

| Session | Mean power | Peak (mean of laps) | GPU util. | Max VRAM | Max temp |
|---|---|---|---|---|---|
| 1 | 45.1 W | 53.9 W | 31.0 % | 3.26 GB | 61 C |
| 2 | 44.6 W | 54.5 W | 31.4 % | 3.05 GB | 61 C |
| 3 | 44.1 W | 53.3 W | 32.1 % | 3.09 GB | 61 C |

Use the **power** figure only for TinyLlama. Laps last 10-21 s because each answer has a different length, so Wh per lap varies by 14-19 % and the script does not count tokens, so energy per token cannot be derived from these files.

GPU idle power measured at the start of each session: 10.7, 11.3 and 12.9 W.

## Caveats

- **GPU only.** Values come from `nvidia-smi` (`power.draw`, sampled every 0.5 s). They do not include CPU, motherboard, drives or PSU losses. For wall power use a plug-in meter.
- Wh per lap = mean power x lap duration, with the daemon already loaded. Model load is not included (lap 0 is discarded).
- One machine, one driver, one OS. Not a statement about NeuroBrix on other hardware.
- The Triton engine could not be measured: on Ada (RTX 40) `--triton` stops with `autotune_screen_max_bytes` missing from the hardware profile in 0.7.10 (see NeuroBrix/neurobrix#34).
- Sana only runs here in `compiled` mode with `triton-windows` installed; without it the daemon fails with `No module named 'triton'`.

## Reproduce

```powershell
python -m venv nbx
.\nbx\Scripts\Activate.ps1
$env:PYTHONUTF8 = "1"
pip install "neurobrix[pytorch]==0.7.10"
neurobrix setup --branch pytorch
pip install "triton-windows>=3.8,<3.9"
neurobrix import TinyLlama/TinyLlama-1.1B-Chat-v1.0 --no-keep
neurobrix import Efficient-Large-Model/Sana_1600M_1024px_MultiLing_diffusers --no-keep
python measure_power.py --sana Efficient-Large-Model/Sana_1600M_1024px_MultiLing_diffusers -n 30
```

Close everything that uses the GPU and do not touch the PC while it runs. Each run writes a `resultados_<date>` folder with `vueltas.csv` and `resumen.txt`. `--encadenar` makes TinyLlama write the prompt that Sana draws; it was not used for these results.

## Files

- `measure_power.py`: measurement script. Starts and stops the NeuroBrix daemon between models, samples `nvidia-smi`, writes one CSV row per lap.
- `data/session1..3/vueltas.csv`: one row per lap (prompt, seconds, mean/peak W, Wh, GPU utilisation, max VRAM, max temperature).
- `data/session1..3/resumen.txt`: summary printed by the script (the session 1 one includes the anomalous lap).

Raw `nvidia-smi` samples and logs are not published.

## Discussion

- NeuroBrix Discussions, Show and tell: https://github.com/orgs/NeuroBrix/discussions/134 (results from other cards and OSes are welcome there)

## Related NeuroBrix issues

- NeuroBrix/neurobrix#34 (WDDM profile, Triton on Ada)
- NeuroBrix/neurobrix#131 (Windows default-encoding problems)
- NeuroBrix/neurobrix#112 (`layer_streaming` performance)

## Licence

MIT, see `LICENSE`.
