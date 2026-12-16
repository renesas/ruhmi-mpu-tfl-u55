# RUHMI V3.0

Source code and related files for the RZ/G3E support package, provided as part of the RUHMI framework. This repository is `ruhmi-mpu-tfl-u55`.

[RUHMI](https://www.renesas.com/en/software-tool/ruhmi-framework) (Robust Unified Heterogeneous Model Integration) is a set of tools from Renesas that supports AI application development for Renesas MCU and MPU products.

**RUHMI V3.0** brings an AI model to the Arm Ethos-U55 NPU of the Renesas RZ/G3E. You bring an ONNX or TFLite model, convert and quantize it on an Ubuntu host PC with the RUHMI tools, and run it on the board with the BSP and the AI helper / benchmark program.

## Contents

- [Overview](#overview)
- [Supported Platform](#supported-platform)
- [Versions](#versions)
- [Quick Start Guide](#quick-start-guide)
- [BSP, AI Helper and Benchmark Program](#bsp-ai-helper-and-benchmark-program)
- [Application Examples](#application-examples)
- [Model Benchmark](#model-benchmark)
- [Documentation](#documentation) (release notes, getting help)
- [File Configuration](#file-configuration)
- [License](#license)

----

## Overview

### RUHMI at a Glance

RUHMI helps developers prepare, optimize, and deploy AI models on the Renesas RZ/G3E MPU. It provides MPU model-preparation utilities and integrates third-party tools through a common command-line interface. Optional ONNX simplification and ONNX-to-TensorFlow Lite conversion are performed by third-party tools such as `onnxsim` and `onnx2tf`, invoked through the RUHMI `onnxTools` wrapper. Calibration and quantization support model preparation, while the Arm Vela compiler prepares compatible quantized models for Ethos-U55 acceleration.

Choose the execution path according to the model and application requirements:

- **Direct MPU execution:** Run compatible FP32 or INT8 TFLite models on the Cortex-A CPU without additional quantization or Vela compilation.
- **Ethos-U55 acceleration:** Compile a compatible quantized TFLite model with Vela, then execute it using the TFLite runtime and Ethos-U delegate. A floating-point model needs suitable quantization first; an already-compatible INT8 model can skip that step.

![RUHMI V3.0 at a glance: optional model conversion, direct FP32 or INT8 execution on the MPU CPU, or quantized model compilation with Vela for Ethos-U55 acceleration](./docs/images/ruhmi_at_a_glance.jpg)

**Third-party tools:** The RUHMI `onnxTools` component is an integration wrapper, not a Renesas implementation of `onnxsim` or `onnx2tf`. The underlying tools are independently developed and retain their respective upstream licenses, release cycles, and documentation. Arm Vela is also third-party software. See [ONNX Tools third-party documentation](./install/ONNX_TOOLS.md) and [License listing example and inspection commands](./install/license_listing_example.md) for further information.

### Example workflow: Preparing a model for Ethos-U55 acceleration

The detailed diagram below illustrates the NPU preparation and deployment path. Calibration, quantization, and Vela compilation are **not required** for direct CPU execution of a compatible TFLite model.


[![RUHMI V3.0: an ONNX model is optionally simplified with ruhmi onnxTools onnxsim and converted to TFLite with ruhmi onnxTools onnx2tf; calibration data is created with ruhmi mpuCompiler mpu_make_calibration_data.py; ruhmi mpuCompiler mpu_generate_model_data.py quantizes the model to INT8 and compiles it with Vela for the Arm Ethos-U55; the output folder is copied to the BSP of the RZ/G3E board and runs with the TFLite runtime](./docs/images/ruhmi_v3_overview.png)](./docs/images/ruhmi_v3_overview.svg)

*Click the picture for the vector version.*

The flow has five steps:

| Step | What happens | With |
|:---|:---|:---|
| **1. Simplify** (optional) | The ONNX graph is simplified, often before the conversion. | `ruhmi onnxTools onnxsim` |
| **2. Convert** | An ONNX model is converted to a TFLite model. A TFLite model is used as it is. | `ruhmi onnxTools onnx2tf` |
| **3. Calibrate** | Calibration data is created for a floating-point TFLite model, from images or synthetic data. | `ruhmi mpuCompiler mpu_make_calibration_data.py` |
| **4. Compile** | A floating-point model is quantized to INT8 with the calibration data (`--quantize --calib-data`); an INT8 model is compiled as it is. Vela compiles the model for the Ethos-U55. The result is an output folder. | `ruhmi mpuCompiler mpu_generate_model_data.py` |
| **5. Deploy and run** | The output folder is copied to the board and runs with an application or with the AI helper / benchmark program. Before that, the Vela report is inspected for operators that stay on the CPU. | BSP, application examples (see [Application Examples](./application_examples/README.md)) |

Not every model is faster on the NPU. Before you decide where a model should run, see the [Model Benchmark](./docs/MODEL_BENCHMARK.md).

----

## Supported Platform

| Platform | AI accelerator | Host tools |
|:---|:---|:---|
| [RZ/G3E-EVKIT](https://www.renesas.com/en/design-resources/boards-kits/rz-g3e-evkit) | Arm Ethos-U55 NPU (256 MACs) | `ruhmi mpuCompiler`, `ruhmi onnxTools` |

The host is an Ubuntu PC. <!--p-->Ubuntu 22.04, 24.04 and 26.04 LTS (x86-64) passed the installation check of this release (2026-12-16); see the [release notes](./RELEASE_NOTES.md). Ubuntu in WSL2 is expected to work and has not been tested.<!--/p--> See [Installation](./install/README.md).

----

## Versions

| Component | Version | Note |
|:---|:---|:---|
| Repository documentation | RUHMI V3.0 | repository `ruhmi-mpu-tfl-u55`; bundled installers carry the version label 3.0-rc1 |
| RUHMI tools (installers) | 3.0-rc1 | `install/ruhmi-*-3.0-rc1_setup.sh`; the label is printed by `--version` and written to every `model.json` |
| Model generator, calibration script | 3.0.5, 3.0.3 | `mpu_generate_model_data.py`, `mpu_make_calibration_data.py` |
| Vela | 5.2.0 | compiles the model for the Ethos-U55 |
| Ubuntu host | <!--p-->22.04, 24.04 and 26.04 validated, see [release notes](./RELEASE_NOTES.md)<!--/p--> | Python 3.10, see [Installation](./install/README.md) |
| Board software | the matching board image and SDK, from the [RZ/G3E Ethos Support Package](https://www.renesas.com/en/software-tool/rzg3e-ethos-support-package#downloads) | SDK folder documented in the examples: `/opt/rz-vlp/5.0.14/` |

The RUHMI tools carry their own version label (3.0-rc1); V3.0 is the name of this release. The Renesas **RZ/G3E Ethos Support Package v3.0** is a separate deliverable; its official entry page, with the downloads, is [RZ/G3E Ethos Support Package | Renesas](https://www.renesas.com/en/software-tool/rzg3e-ethos-support-package#downloads).

----

## Quick Start Guide

1. **Create the BSP**: the boot image and the SDK. Start at the official page [RZ/G3E Ethos Support Package | Renesas](https://www.renesas.com/en/software-tool/rzg3e-ethos-support-package#downloads), then see the external page in [BSP, AI Helper and Benchmark Program](#bsp-ai-helper-and-benchmark-program).
2. **Install the host tools** `ruhmi mpuCompiler` and `ruhmi onnxTools` with the installers of [Installation](./install/README.md) ([download the two installers](./install/README.md#download-the-installers), no clone needed), or install only the two Python scripts as described in [Standalone tools](./install/minimal/README.md).
3. **Prepare the model**: simplify an ONNX model and convert it with `onnx2tf`, or use a TFLite model as it is.
4. **Create the calibration data** for a floating-point TFLite model. The input range and the preprocessing must match the model.
5. **Compile the model.** The result is the output folder with `config.yaml`, `manifest.json`, `generate.log` and, per model, the Vela model, the reference input and output and `model.json`.
6. **Copy the output folder to the board** and run it, see [Application Examples](#application-examples).

The commands, as documented in [Installation](./install/README.md#6-typical-model-workflow) and [Standalone tools](./install/minimal/README.md):

```bash
# ONNX: simplify (optional), then convert to TFLite
ruhmi onnxTools onnxsim ./model.onnx ./model_simplified.onnx
ruhmi onnxTools onnx2tf -i ./model_simplified.onnx -o ./converted_model

# floating-point TFLite: calibration data from images, then quantize and compile
ruhmi mpuCompiler mpu_make_calibration_data.py images ./pictures ./calibration \
  --model ./model_fp32.tflite --range 0 255
ruhmi mpuCompiler mpu_generate_model_data.py --quantize \
  --calib-data ./calibration ./model_fp32.tflite ./output_quantized

# INT8 TFLite: compile as it is
ruhmi mpuCompiler mpu_generate_model_data.py ./model_int8.tflite ./output_int8
```

Check the actual output of `onnx2tf` before you pass a `.tflite` file to the compiler: the conversion is neither a quantization nor an Ethos-U55 compilation.

----

## BSP, AI Helper and Benchmark Program

The official entry page of the RZ/G3E Ethos Support Package, with the downloads: [RZ/G3E Ethos Support Package | Renesas](https://www.renesas.com/en/software-tool/rzg3e-ethos-support-package#downloads)

For the creation of the boot image (BSP) and the SDK, and for the AI helper / benchmark program, please visit the following page:

https://renesas-rz.github.io/rz-ethos-u-docs/getting-started/prepare-environment/

----

## Application Examples

The application examples (image classification and face detection) are delivered with the compiler, not as source folders of this repository, and they contain **no models**. [Application Examples](./application_examples/README.md) explains how to get them and how to get the models:

```bash
ruhmi mpuCompiler examples get all --type source --output <existing folder>
```

![Rendering of the image classification display on the RZ/G3E](./application_examples/images/image-classification-overview.png)

*A rendering of the display of the image classification example (plain and presentation view); the numbers are examples.*

----

## Model Benchmark

[Model Benchmark: CPU and Ethos-U55](./docs/MODEL_BENCHMARK.md) compares the inference latency of 21 models on the RZ/G3E: on the Cortex-A55 CPU with one, two or three threads, and on the Ethos-U55 through the TensorFlow Lite delegate. In the measured setup 11 models are fastest on the U55, 9 on a CPU configuration and 1 is a tie. The page shows which models profit from the NPU and which do not, explains why, and gives a recommended practice for choosing the target.

[![Horizontal bars: how many times faster the Ethos-U55 or the best CPU configuration is, for each of the 21 models, on a logarithmic scale](./docs/images/benchmark_u55_vs_cpu.png)](./docs/MODEL_BENCHMARK.md)

----

## Documentation

All pages of this repository. Every page links back to its parent at the top, and to this page.

- **Installation**
  - [Installation of the RUHMI tools (automatic)](./install/README.md)
  - [License listing example and inspection commands](./install/license_listing_example.md)
    - [Standalone tools: calibration data and model conversion](./install/minimal/README.md)
- **Application examples**
  - [Application Examples: get the examples and the models](./application_examples/README.md)
- **Reference**
  - [Release notes: what is new, validated environments, known limits](./RELEASE_NOTES.md)
  - [Getting help and what to attach to a report](./SUPPORT.md)
  - [Model Benchmark: CPU and Ethos-U55](./docs/MODEL_BENCHMARK.md)
- **Licenses and notices**
  - [Licensing of the standalone tools](./install/minimal/LICENSES.md)
  - [ONNX Tools third-party documentation](./install/ONNX_TOOLS.md)
  - [ONNX-to-TFLite conversion best practices](./install/ONNX_TO_TFLITE_BEST_PRACTICES.md)  
  - [Makeself 2.7.1: GPL-2.0 license and local patch](./third_party/makeself/README.md)

----

## File Configuration

| Directory | Details |
|:---|:---|
| [install](./install/README.md) | The two RUHMI installers, the standalone Python scripts (`install/minimal`) and the installer licenses |
| [application_examples](./application_examples/README.md) | How to get the two sample applications (`ruhmi mpuCompiler examples get all`) and their models |
| docs | The [model benchmark](./docs/MODEL_BENCHMARK.md) and the pictures (`docs/images`) |
| [LICENSE](./LICENSE) | Apache License 2.0 |

----

## License

See [LICENSE](./LICENSE). The license information for the installers, the standalone scripts, the models and the third-party code is in the pages listed under [Licenses and notices](#documentation).
