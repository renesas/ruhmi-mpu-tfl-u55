[<- RUHMI V3.0](../README.md)  
# RZ/G3E Model Benchmark: CPU and Ethos-U55

This page compares the inference latency of 21 models on the Renesas RZ/G3E: on the Arm Cortex-A55 CPU with one, two or three threads, and on the Arm Ethos-U55 NPU through the TensorFlow Lite Ethos-U delegate. It shows which target is the fastest in the measured setup, why the answer differs from model to model, and how to choose.

All latencies are **milliseconds per inference** (median); lower is better. The factors on this page are derived from the table; no additional measurements were made for them.

## Contents

- [At a glance](#at-a-glance)
- [Measurement setup](#measurement-setup)
- [Results](#results)
- [Reading the results](#reading-the-results)
- [Why the fastest target varies](#why-the-fastest-target-varies)
- [Application-level observations](#application-level-observations)
- [Recommended practice](#recommended-practice)
- [Known limitations and cautions](#known-limitations-and-cautions)
- [Source and provenance](#source-and-provenance)
- [Related pages](#related-pages)

## At a glance

- **11 of 21 models are fastest on the U55, 9 on a CPU configuration and 1 is a tie** (ResNet8: 1.07 ms on CPU 3T and on the U55). The ranking uses only the values shown in the table.
- **Large networks usually profit from the U55.** 8 of the 10 models with a 3-thread CPU latency of 8 ms or more are fastest on the U55. The exceptions are the detectors YOLOX Tiny and NanoDet.
- **Very small networks are faster on the CPU.** All 6 models with a 3-thread CPU latency of 1.6 ms or less are fastest on the CPU or tied: ResNet8, Visual Wake Words, MCUNet, KWS, RNNoise, AD Autoencoder.
- **The U55 path has a fixed cost per inference**, reported as about 0.8 ms. The smallest U55 latencies in the table are 0.52 ms (KWS) and 0.79 ms (RNNoise), so the cost is not the same for every model.
- **Check the delegation, not only the speed.** NanoDet ran only partly on the NPU (5 of 9 nodes) and is 5.3 times slower on the U55 than on three CPU threads; ShuffleNet V2 is 4.9 times slower.
- **An idle latency is not an application frame rate.** Camera, display and CPU work compete with the NPU for memory bandwidth and CPU time, see [Application-level observations](#application-level-observations).

## Measurement setup

| Item | Setting |
|---|---|
| Board | RZ/G3E development board with a Cortex-A55 CPU and an Arm Ethos-U55 NPU |
| CPU | 1.7 GHz, performance governor |
| NPU | Ethos-U55-256 at 1 GHz |
| Runtime | TensorFlow Lite 2.20; XNNPACK for the CPU, the Ethos-U delegate for the NPU |
| Compiler | Vela 5.2.0 with `Size` optimization and the `Dedicated_Sram` memory mode, see [Standalone tools](../install/minimal/README.md) |
| Value | Reported median inference latency, not the latency of a whole application |
| Method | One process per configuration. For each of 3 inputs: 2 warm-up and 10 timed `Invoke()` calls; the value is the median of the timed calls |
| Threads | CPU runs: 1, 2 or 3 threads, pinned to the cores 0 to N-1. The U55 runs used 2 CPU threads |
| Cross-check | The TFLite `benchmark_model` tool reports values that are about 1.5 % lower |
| Column "CPU + U55" | The delegate path: CPU and NPU together, including the invocation overhead |
| FP32 | CPU only, for reference; some models have no FP32 counterpart |
| Column "Fastest" | Recomputed from the CPU 1T, 2T, 3T and U55 values of the table |

## Results

### INT8 models: CPU 1T / 2T / 3T and CPU + U55

| Model | Quantization | CPU 1T | CPU 2T | CPU 3T | CPU + U55 | Fastest | U55 versus best CPU |
|---|---|---:|---:|---:|---:|---|---|
| MobileNet V1 | INT8 | 7.32 | 3.93 | 2.96 | 2.01 | **U55** | U55 1.47× |
| MobileNet V2 | INT8 | 38.99 | 20.75 | 14.83 | 8.28 | **U55** | U55 1.79× |
| MobileNet V3 Small | INT8 | 6.42 | 3.80 | 2.88 | 4.07 | **CPU 3T** | CPU 1.41× |
| ResNet8 | INT8 | 2.82 | 1.49 | 1.07 | 1.07 | **CPU 3T / U55** | equal |
| SqueezeNet 1.1 | INT8 | 27.73 | 14.58 | 10.42 | 4.66 | **U55** | U55 2.24× |
| Visual Wake Words | INT8 | 1.28 | 0.73 | 0.53 | 0.95 | **CPU 3T** | CPU 1.79× |
| MCUNet | INT8 | 3.28 | 1.99 | 1.53 | 1.83 | **CPU 3T** | CPU 1.20× |
| ShuffleNet V2 | INT8 | 9.45 | 6.27 | 5.03 | 24.58 | **CPU 3T** | CPU 4.89× |
| BlazeFace | INT8 | 8.29 | 4.52 | 3.35 | 2.17 | **U55** | U55 1.54× |
| Face Landmark | INT8 | 45.26 | 41.56 | 40.29 | 4.09 | **U55** | U55 9.85× * |
| YOLO-Fastest 1.1 | INT8 | 35.88 | 18.91 | 13.73 | 11.76 | **U55** | U55 1.17× |
| YOLOX Tiny | INT8 | 60.85 | 32.98 | 23.79 | 28.18 | **CPU 3T** | CPU 1.18× |
| NanoDet | INT8 | 62.17 | 34.28 | 25.28 | 133.59 | **CPU 3T** | CPU 5.28× |
| PoseNet | INT8 | 23.57 | 12.48 | 8.86 | 4.08 | **U55** | U55 2.17× |
| KWS | INT8 | 0.51 | 0.31 | 0.24 | 0.52 | **CPU 3T** | CPU 2.17× |
| YAMNet | INT8 (W8A16) | 268.11 | 268.23 | 267.97 | 5.75 | **U55** | U55 46.6× * |
| RNNoise | INT8 | 0.08 | 0.23 | 0.24 | 0.79 | **CPU 1T** | CPU ≈10× |
| TinyWav2Letter | INT8 | 36.58 | 18.95 | 13.02 | 6.02 | **U55** | U55 2.16× |
| AD Autoencoder | INT8 | 0.08 | 0.08 | 0.07 | 0.86 | **CPU 3T** | CPU ≈12× |
| AD MicroNet | INT8 | 6.24 | 3.35 | 2.40 | 1.52 | **U55** | U55 1.58× |
| MobileFaceNet | INT8 | 20.83 | 10.97 | 8.01 | 3.75 | **U55** | U55 2.14× |

The last column is derived: the latency of the fastest CPU configuration (1T, 2T or 3T) divided by the latency of CPU + U55. "U55 1.47×" means that the U55 is 1.47 times as fast as the best CPU configuration; "CPU 4.89×" means that the CPU is 4.89 times as fast as the U55. The YAMNet row uses W8A16 quantization.

\* The INT8 CPU path is slower than the FP32 CPU path for Face Landmark and YAMNet, see [Reading the results](#reading-the-results).

![Horizontal bars: how many times faster the Ethos-U55 or the best CPU configuration is, for each of the 21 models, on a logarithmic scale](./images/benchmark_u55_vs_cpu.png)

### FP32 CPU reference

| Model | FP32 CPU 1T | FP32 CPU 2T | FP32 CPU 3T |
|---|---:|---:|---:|
| MobileNet V1 | 17.67 | 9.98 | 7.41 |
| MobileNet V2 | 123.35 | 67.72 | 49.47 |
| MobileNet V3 Small | 16.12 | 9.55 | 7.64 |
| ResNet8 | 9.09 | 4.77 | 3.40 |
| SqueezeNet 1.1 | 114.29 | 60.60 | 43.73 |
| Visual Wake Words | 2.98 | 1.78 | 1.42 |
| MCUNet | 4.13 | 2.59 | 2.14 |
| ShuffleNet V2 | 22.15 | 13.73 | 10.86 |
| BlazeFace | 17.96 | 10.07 | 7.63 |
| Face Landmark | 24.71 | 14.39 | 11.40 |
| YOLO-Fastest 1.1 | 82.57 | 47.55 | 37.62 |
| YOLOX Tiny | 253.55 | 138.68 | 100.5 |
| NanoDet | 266.01 | 150.66 | 110.86 |
| PoseNet | 91.57 | 48.33 | 34.06 |
| KWS | 0.88 | 0.55 | 0.42 |
| YAMNet | 23.60 | 13.29 | 10.06 |
| RNNoise | n/a | n/a | n/a |
| TinyWav2Letter | 165.86 | 82.98 | 60.87 |
| AD Autoencoder | 0.25 | 0.18 | 0.24 |
| AD MicroNet | n/a | n/a | n/a |
| MobileFaceNet | n/a | n/a | n/a |

`n/a`: no FP32 counterpart.

## Reading the results

**The U55 is clearly faster (10 models, more than 1.25 times).** SqueezeNet 1.1 (2.24×), PoseNet (2.17×), TinyWav2Letter (2.16×), MobileFaceNet (2.14×), MobileNet V2 (1.79×), AD MicroNet (1.58×), BlazeFace (1.54×), MobileNet V1 (1.47×), and, with a slow INT8 CPU path, Face Landmark (9.85×) and YAMNet (46.6×).

**The CPU is clearly faster (7 models, the U55 is less than 0.8 times as fast as the best CPU).** AD Autoencoder (≈12×), RNNoise (≈10×), NanoDet (5.28×), ShuffleNet V2 (4.89×), KWS (2.17×), Visual Wake Words (1.79×), MobileNet V3 Small (1.41×). The smallest networks are dominated by the fixed cost of the NPU path; ShuffleNet V2 and NanoDet show that acceleration can be counterproductive when the graph maps poorly to the NPU.

**Close decisions (4 models, within 25 percent).** ResNet8 (equal), MCUNet (CPU 1.20×), YOLO-Fastest 1.1 (U55 1.17×), YOLOX Tiny (CPU 1.18×). Here the CPU availability of the application and the variability of the latency should decide.

**More CPU threads do not always help.** 17 of the 21 models run 1.88 to 2.81 times as fast on three threads as on one. Four do not: RNNoise (0.33×), YAMNet (1.00×), Face Landmark (1.12×), AD Autoencoder (1.14×); RNNoise is even slower with more threads, and the 1.14× of AD Autoencoder is within the rounding of 0.07 and 0.08 ms. For these models the second and third core are better left to the application.

**INT8 on the CPU is not always faster than FP32.** Face Landmark (45.26 ms INT8 against 24.71 ms FP32 on one thread) and YAMNet (268.11 ms against 23.60 ms) are slower in INT8 on the CPU. This is a property of the tested runtime and kernel support, not a general advantage of floating-point models; YAMNet uses W8A16 quantization. Compared with the faster FP32 CPU path (3 threads) the U55 is still ahead, by 2.79× for Face Landmark and 1.75× for YAMNet, which is much less than the factors of the main table.

## Why the fastest target varies

### Fixed delegate and driver overhead

The reported direct-drive path costs approximately 0.8 ms per inference for submission, synchronization, ioctl and driver work, and cache maintenance. For networks that the CPU runs in fractions of a millisecond this is a large share. The quoted value is approximate: the smallest U55 latency in the table, 0.52 ms for KWS, is below it, so the overhead is not one constant for every model. Do not equate the theoretical throughput of the NPU with application-level latency.

### Delegation coverage and graph structure

A model processed by Vela is not necessarily fully accelerated. Tensor rearrangement, channel-shuffle operations or unsupported operations can lead to CPU fallbacks and repeated NPU submissions. NanoDet was reported as partly delegated (5 of 9 nodes). Always inspect the delegated-node count at run time, and compare the actual outputs as well as the latency. A floating-point model can run entirely on the CPU even when the toolchain accepts it.

### CPU and memory contention

Camera DMA, display processing, CPU work and NPU accesses can compete for DDR bandwidth. Even in the `Dedicated_Sram` memory mode the NPU may read weights from DDR, and the CPU work of the driver can slow down under load. An idle-model latency is therefore no guarantee of a sustained application frame rate.

## Application-level observations

A separate image-classification camera experiment reported three operating modes:

| Mode | Inference median (ms) | Inference p95 (ms) | Application FPS | Missed frames |
|---|---:|---:|---:|---:|
| Camera, no display | 9.2 | 9.8 | 29.9 | 0 % |
| Camera + GUI | 11.8 | 15.1 | 27.3 | 2.4 % |
| Camera + GUI + OpenCL | 9.6 | 13.9 | 29.3 | 0.6 % |

At 30 FPS a camera frame arrives about every 33.3 ms. In all three modes the inference p95 stays below half of that period (at most 45 %), which suggests that the differences in FPS and missed frames come from the rest of the pipeline (display, rendering, CPU contention) and not from the inference time alone. The GUI raises the median by 2.6 ms and the p95 by 5.3 ms; OpenCL brings the median back close to the value without display.

A frame counts as missed when the period of the loop is longer than 50 ms (1.5 frame periods at 30 FPS); each run lasted 60 s. FPS is the average rate and the missed-frame share counts the long loop periods, so the two are different measures and must not be derived from each other.

## Recommended practice

**Choosing the target for a model**

1. Compile the model and read the Vela report for operators that stay on the CPU, see [Standalone tools](../install/minimal/README.md).
2. Measure the CPU (1, 2 and 3 threads) and the U55 with your own model, because the table cannot be transferred to a different network.
3. Repeat under the load of your application, and choose by the supported execution path, the CPU resources that remain and the behavior under load, not by the fastest idle result alone.

**Publishing benchmark results**

1. **Idle inference:** the medians of CPU 1T/2T/3T and U55, with the exact model, quantization, toolchain, delegate and Vela settings.
2. **Loaded inference:** repeat with a defined CPU and memory background load; report the median, the p95 and the maximum, and the specification of the load.
3. **Application performance:** the frame rate of the whole pipeline, the missed frames and the CPU utilization for camera and display workloads.
4. **Correctness:** check the model inputs, the order of several input tensors, the expected outputs and the actual NPU delegation.
5. **Accuracy:** report dataset accuracy separately from the agreement of outputs for a fixed input and from the speed.

## Known limitations and cautions

- The values come from one board and software setup. They are not guaranteed performance specifications.
- The models have different types and quantization formats, so the timings of different models do not measure equivalent workloads.
- The CPU and the U55 columns are different execution paths and can occupy different amounts of CPU time.
- The factors are computed from the rounded latencies of the table and can be 0.01 off. Latencies below 0.1 ms are given with two decimals only, so ratios that use them are rough (RNNoise, AD Autoencoder).
- The Vela-generated binaries of NanoDet were reported to differ in their hashes between builds, although the tested outputs stayed correct. Do not make a fixed binary hash a requirement of a benchmark result.
- Some multi-input configurations can bind the inputs wrongly without an error if the tensor order is wrong.
- A separate sustained high-load test with YOLOX FP32 caused unexpected board resets. The suspected power-integrity cause was not confirmed. Treat the stability of the system as a separate qualification item.

## Source and provenance

- The measurements come from the RZ/G3E benchmarking work of November 2026: a benchmark table, a follow-up discussion (invocation overhead, CPU threading, camera and GUI interference, delegation, benchmarking method) and a preliminary cross-platform comparison.
- This page is a curated interpretation of the reported measurements. No new board benchmark was run for it, and the factors and groups on this page are computed from the reported table.

## Related pages

- [Standalone tools](../install/minimal/README.md): compiling models with Vela for the RZ/G3E, and the Vela report
- [Application Examples](../application_examples/README.md): the sample applications that run on the board
- Image Classification example (`examples/image-classification/source/README.md` of the package)
