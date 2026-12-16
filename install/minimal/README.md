[<- Installation](../README.md) | [RUHMI V3.0](../../README.md)  
# RUHMI MPU: standalone TFLite / Ethos-U55 tools

Installation and usage on Ubuntu 22.04, 24.04 and 26.04 LTS

This directory provides two command-line tools for preparing TFLite models for the Renesas RZ/G3E Ethos-U55:

- **`mpu_make_calibration_data.py`** creates representative calibration samples from images or synthetic data.
- **`mpu_generate_model_data.py`** compiles quantized TFLite models with Arm Vela, optionally quantizes a floating-point model first, and generates reference input/output files for the Renesas Model Executor.

The instructions below start **after extracting the distributed ZIP**. For managed installation of both plugins instead, see [Automatic installation](../README.md). Run all commands on the Ubuntu development PC, not on the RZ/G3E target. No Docker or RUHMI framework installation is required for this standalone workflow.

![Host-to-NPU preparation workflow](images/workflow-overview.jpg)

## 1. Directory layout

Navigate to the extracted package's `install/minimal` directory. It contains:

```text
ruhmi-mpu-tfl-u55/
└── install/
    ├── ruhmi-mpu-tfl-u55-3.0-rc1_setup.sh
    ├── ruhmi-onnx-tools-3.0-rc1_setup.sh
    └── minimal/
        ├── README.md
        ├── LICENSES.md
        ├── LICENSE-Apache-2.0.txt
        ├── mpu_make_calibration_data.py
        ├── mpu_generate_model_data.py
        ├── python_version.conf
        ├── requirements-mpu.txt
        ├── requirements-mpu-optional.txt
        ├── RZG3E_vela.ini
        ├── devices/
        │   └── rzg3e.conf
        └── images/
            ├── workflow-overview.jpg
            └── calibration-and-deployment.jpg
```

The two `*_setup.sh` files are separate RUHMI installers and **are not needed** for the standalone installation described here. The `images/` directory contains the illustrations used in this README. License information is in `LICENSES.md`.

The RZ/G3E profile (`devices/rzg3e.conf`) selects the Vela configuration (`RZG3E_vela.ini`); both are already included. Do not move or rename them.

## 2. Prepare Ubuntu

Open a terminal in the extracted directory:

```bash
cd /path/to/extracted/ruhmi-mpu-tfl-u55/install/minimal
pwd
ls python_version.conf requirements-mpu*.txt mpu_*.py RZG3E_vela.ini devices/rzg3e.conf
```

Replace `/path/to/extracted` with the location where you extracted the ZIP.

Install the basic system tools and read the required Python version from the included configuration:

```bash
sudo apt update
sudo apt install -y ca-certificates software-properties-common build-essential

PYTHON_VERSION="$(sed -n 's/^PYTHON_VERSION=\([0-9][0-9]*\.[0-9][0-9]*\)[[:space:]]*$/\1/p' python_version.conf | head -n 1)"
test -n "$PYTHON_VERSION" || { echo 'Invalid python_version.conf'; exit 1; }
echo "Required Python: $PYTHON_VERSION"
```

### Ubuntu 22.04 LTS

Python 3.10 (the currently configured version) is available in the Ubuntu 22.04 repositories. For another configured version, first verify that your configured Ubuntu repositories provide it:

```bash
sudo apt install -y "python${PYTHON_VERSION}" "python${PYTHON_VERSION}-venv" "python${PYTHON_VERSION}-dev"
```

### Ubuntu 24.04 and 26.04 LTS

The currently configured Python 3.10 is not the default interpreter on these releases. If approved by your organization, the community-maintained Deadsnakes PPA provides alternative Python versions. Confirm that your configured version is available for your Ubuntu release and CPU architecture:

```bash
sudo add-apt-repository -y ppa:deadsnakes/ppa
sudo apt update
apt-cache policy "python${PYTHON_VERSION}"
sudo apt install -y "python${PYTHON_VERSION}" "python${PYTHON_VERSION}-venv" "python${PYTHON_VERSION}-dev"
```

If the required version is not available, use an organization-approved Python installation of the same major/minor version. Do not replace Ubuntu's system `/usr/bin/python3`.

## 3. Create the Python virtual environment

The package specifies the required Python version in `python_version.conf`. From the same terminal and directory as Section 2, create the environment:

```bash
cd /path/to/extracted/ruhmi-mpu-tfl-u55/install/minimal

PYTHON_BIN="$(command -v "python${PYTHON_VERSION}")" || { echo "Python ${PYTHON_VERSION} is not installed"; exit 1; }
"$PYTHON_BIN" --version

"$PYTHON_BIN" -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python --version
```

The current configuration requests Python 3.10. Confirm that `python --version` shows the configured version.

### Install dependencies

**Recommended installation:** includes TensorFlow for FP32-to-INT8 quantization, Pillow for image-based calibration and JUnit reporting support.

```bash
python -m pip install -r requirements-mpu-optional.txt
python -m pip check
```

**Smaller alternative:** for existing quantized models and random calibration generation only:

```bash
python -m pip install -r requirements-mpu.txt
python -m pip check
```

Use **one** of the two options above. The optional requirements file already includes the core requirements. The pinned core versions include `ethos-u-vela==5.2.0`, `numpy==1.26.4`, `PyYAML==6.0.1` and `tflite_runtime_nightly==2.20.0.dev20250409`. The full set also specifies `tensorflow==2.18.0`.

### Check the installation

```bash
python -c 'import numpy, yaml; print("Python packages OK")'
python mpu_make_calibration_data.py --help
python mpu_generate_model_data.py --help
python mpu_generate_model_data.py --version
```

These commands should complete without a missing-module or missing-device-profile error. They check the Python environment and command-line entry points; they do not compile a model.

## 4. Generate calibration data

![Calibration and deployment overview](images/calibration-and-deployment.jpg)

The calibration script supports two subcommands: `random` and `images`. Calibration is needed when converting a **floating-point** TFLite model to INT8. The input shape, numerical range and preprocessing must match the model.

### Example 1: generate synthetic calibration data

This example requires no model file and is suitable for checking the calibration script:

```bash
python mpu_make_calibration_data.py random ./calib_demo \
    --input-shape 1,224,224,3 --range 0 255 \
    --kind natural --count 20 --seed 42

ls ./calib_demo
```

Expected files include `calib_000.npy` through `calib_019.npy` and `calibration.json`. Synthetic samples are useful for a workflow check, but do not establish model accuracy.

### Example 2: calibrate for an actual floating-point model

The script can read the input shape from a `.tflite` model:

```bash
python mpu_make_calibration_data.py random ./calib_model \
    --model /path/to/model_fp32.tflite --range -1 1 --count 20
```

Replace the model path and `--range` with values appropriate to your model.

### Example 3: calibration from real images

Requires the full dependency installation and a folder of representative images:

```bash
python mpu_make_calibration_data.py images /path/to/pictures ./calib_images \
    --model /path/to/model_fp32.tflite --range 0 255
```

Supported picture formats include PNG and JPEG. Use the preprocessing and input range required by the model, not necessarily `0 255`. The script writes `.npy` files and `calibration.json`.

## 5. Compile models for RZ/G3E

Use `mpu_generate_model_data.py` to compile an existing INT8 TFLite model or quantize and compile a floating-point model. The default device is `rzg3e` (Ethos-U55, 256 MACs). The included profile uses `RZG3E_DIRECT_DRIVE`, `Dedicated_Sram` and the `RZG3E_vela.ini` file.

**You must provide your own `.tflite` model.**

### Example 4: inspect a model

```bash
python mpu_generate_model_data.py --describe /path/to/model_int8.tflite
```

This reports model inputs and outputs without generating a deployment directory.

### Example 5: compile an existing INT8 model

```bash
python mpu_generate_model_data.py --device rzg3e \
    /path/to/model_int8.tflite ./output_int8
```

### Example 6: quantize FP32 using calibration images, then compile

This requires the full dependency installation and the `calib_images` folder created in Example 3:

```bash
python mpu_generate_model_data.py --device rzg3e \
    --quantize --calib-data ./calib_images \
    /path/to/model_fp32.tflite ./output_quantized
```

### Example 7: compile all models in a directory

```bash
python mpu_generate_model_data.py --device rzg3e \
    /path/to/int8_models ./output_batch
```

The input directory is scanned for `.tflite` files. Use a new output directory for each example. Existing output directories may be moved to a backup by the script.

### Output files

For a successful compilation, the output directory contains:

```text
output_int8/
├── config.yaml
├── manifest.json
├── generate.log
└── model_name/
    ├── model_name_vela.tflite
    ├── all-inputs.bin
    ├── expected-outputs.bin
    └── model.json
```

The actual model folder and filename follow the input model's name. Other reports and working files may also be generated. `config.yaml` describes the generated models; `manifest.json` records provenance and hashes; `generate.log` contains the run output. Inspect Vela's report for operators left on the CPU. A successful host compilation does not by itself prove target-board performance or complete NPU execution.

## 6. Reuse the environment

In each new terminal:

```bash
cd /path/to/extracted/ruhmi-mpu-tfl-u55/install/minimal
source .venv/bin/activate
python mpu_generate_model_data.py --help
```

Alternatively, use `.venv/bin/python` in place of `python` without activating the environment.

When finished:

```bash
deactivate
```

## 7. Troubleshooting

| Symptom | Resolution |
|---|---|
| `python3.10: command not found` | Install the version specified in `python_version.conf` and check `command -v python3.10`. |
| `ensurepip is not available` | Install the matching `python3.10-venv` package. |
| `No matching distribution found` | Verify interpreter version, architecture and package-index access. Do not silently change pinned dependencies. |
| `unknown device 'rzg3e'` | Confirm `devices/rzg3e.conf` and `RZG3E_vela.ini` are in the documented relative locations; run the script from this package. |
| TensorFlow not installed | Activate `.venv` and install `requirements-mpu-optional.txt` for `--quantize`. |
| Pillow not installed | Install `requirements-mpu-optional.txt` for `images` mode. |
| Quantization fails or accuracy is poor | Check model input shape, range, image preprocessing and representative data. |
| Output directory already exists | Use a fresh directory; check the tool's backup/`--force` behavior before overwriting anything. |

## 8. Licensing

The Python scripts declare Apache License 2.0. See [LICENSES.md](LICENSES.md) and the [Apache-2.0 license text](LICENSE-Apache-2.0.txt) for the standalone script scope. The two automated installers have [separate original notices](../licenses/). Dependencies installed by pip retain their own licenses.

## 9. Scope and support

- Host: Ubuntu 22.04, 24.04 or 26.04 LTS; Python version comes from `python_version.conf`.
- Target: Renesas RZ/G3E with Arm Ethos-U55; compilation happens on the Ubuntu host.
- Inputs: user-supplied TFLite models and, when needed, calibration images or `.npy` samples.
- The standalone tools do not install the RZ/G3E board BSP or runtime application.
- Host installation and model compilation should be validated on the intended Ubuntu release and target model before deployment.
