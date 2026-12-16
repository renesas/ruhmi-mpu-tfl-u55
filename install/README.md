[<- RUHMI V3.0](../README.md)  
# RUHMI MPU and ONNX Tools: automatic installation (Linux)

![MPU and ONNX automatic-installation workflow](images/automatic-workflow.jpg)

This directory contains two self-extracting RUHMI 3.0-rc1 installers for Ubuntu. Use these installers for the **managed RUHMI environment**, launcher registration, and dedicated Python virtual environments. For installation of the two standalone Python scripts without the RUHMI launcher, see **[Manual installation](minimal/README.md)**.

## Package contents

| File | Purpose |
|---|---|
| `ruhmi-mpu-tfl-u55-3.0-rc1_setup.sh` | Install the MPU TFLite/Ethos-U55 tool, Vela, calibration and model-generation scripts. |
| `ruhmi-onnx-tools-3.0-rc1_setup.sh` | Install ONNX conversion and graph helper programs in a separate Python environment. |
| `minimal/README.md` | Manual installation of the two standalone MPU Python scripts. |

## Supported Ubuntu hosts

<!--p-->Ubuntu **22.04, 24.04 and 26.04 LTS** (x86-64) passed the installation check of these installers (2026-12-16): what was checked, and the checksums of the installers, are in the [release notes](../RELEASE_NOTES.md).<!--/p--> The two 3.0-rc1 installers provision **separate Python virtual environments** and install their own dependencies; the MPU tool uses the Python version configured by its packaged `cfg/python_version.conf` (Python 3.10 in this release). Do not substitute the Ubuntu system Python for the configured interpreter. Ensure internet access for APT and pip, sufficient disk space, and permission to install required Ubuntu packages. For the standalone installation, follow the [manual Python-version procedure](minimal/README.md#2-prepare-ubuntu).

<!--p-->On each validated release the check ran on a machine on which the tools were not installed before. On any other release or architecture, verify the installation yourself (`--check` and one compile) before you rely on it.<!--/p-->

## Requirements

| Item | What you need |
|:---|:---|
| Host | <!--p-->Ubuntu 22.04, 24.04 and 26.04 LTS passed the release check (see the [release notes](../RELEASE_NOTES.md)). Ubuntu in WSL2 is expected to work and has not been tested.<!--/p--> The documented host of the application examples is an x86-64 PC. Native Windows and macOS are not supported. |
| User | A normal user account, **not root**. `sudo` is asked for only to install Ubuntu packages that are missing (Python and its venv package). |
| Network | An internet connection **while installing**: Ubuntu packages (only those that are missing) and Python packages from the package index; the ONNX tools also use the PyTorch CPU index (`download.pytorch.org`). The MPU tool does not need it when it runs. Downloading a model (the download script of an application example) does, and some options of the third-party conversion tools may download files: see their documentation. |
| Disk | Room for two Python environments, one with TensorFlow and Vela (MPU tool) and one with TensorFlow, PyTorch (CPU build) and the conversion tools (ONNX tools): plan several GB. The exact need was not measured. |
| Python | The installers take the version that each tool needs (3.10 for the MPU tool, 3.12 for the ONNX tools) from their configuration, and install it with apt when it is missing. When Ubuntu has no package for that version (for example Python 3.12 on Ubuntu 22.04, or Python 3.10 and 3.12 on Ubuntu 26.04: the checks of the release show both), the installer adds the third-party package source `ppa:deadsnakes/ppa` and installs the version from it: see "What the installers change". Without the installers see [Manual installation](minimal/README.md). |

## Download the installers

You do not need to clone the repository. Download the installer of the tool you need and `SHA256SUMS` into one folder: a click on a link below on the GitHub page of this document, or "Download raw file" on the page of the file.

<!--installers-->
* [ruhmi-mpu-tfl-u55-3.0-rc1_setup.sh](ruhmi-mpu-tfl-u55-3.0-rc1_setup.sh?raw=true): the MPU TFLite/Ethos-U55 tool
* [ruhmi-onnx-tools-3.0-rc1_setup.sh](ruhmi-onnx-tools-3.0-rc1_setup.sh?raw=true): the ONNX conversion tools
* [SHA256SUMS](SHA256SUMS?raw=true): the checksums of both files
<!--/installers-->

Check what you downloaded, in that folder: `sha256sum -c --ignore-missing SHA256SUMS`. The links follow the branch or tag that you are looking at. Without a browser, take the address of the file from its page and use `curl -L -O <address>`.

## 1. Inspect the installers

In the folder that holds the installers (the folder you downloaded them to, or `install` of the extracted ZIP):

```bash
cd /path/to/the/installers
sh ./ruhmi-mpu-tfl-u55-3.0-rc1_setup.sh --info
sh ./ruhmi-onnx-tools-3.0-rc1_setup.sh --info
sh ./ruhmi-mpu-tfl-u55-3.0-rc1_setup.sh --check
sh ./ruhmi-onnx-tools-3.0-rc1_setup.sh --check
```

Both installers use Makeself 2.7.1. The `--check` option verifies the embedded archive checksums without installing anything. Review the installer license prompt before accepting it. The installers may install missing Ubuntu packages, create virtual environments, download Python dependencies, and update RUHMI launcher registration. Network access and appropriate package-installation privileges may be required.

## 2. Automatic installation

Run each installer as your normal user, **not with `sudo`**. The internal installer requests privileges when required for Ubuntu packages:

```bash
sh ./ruhmi-mpu-tfl-u55-3.0-rc1_setup.sh
sh ./ruhmi-onnx-tools-3.0-rc1_setup.sh
```

Read and accept the displayed license terms to proceed. An existing installation may require confirmation before being updated. By default, the packages are placed under:

```text
~/.local/share/renesas/ruhmi/
  ruhmi-mpu-tfl-u55/
  ruhmi-onnx-tools/
```

Each plugin has its **own** virtual environment. The installers register `mpuCompiler` and `onnxTools` with the `ruhmi` launcher and arrange for a launcher link in `~/.local/bin`. If the command is not found after installation, start a new login shell or add `~/.local/bin` to `PATH`.

> These are full installation operations, not harmless checks.

## 3. Verify installation

**Which version is which.** The release is **3.0-rc1**. The tools and files that you see have version numbers of their own, and they are not the release:

| What you run | What it prints | What it is |
|---|---|---|
| `ruhmi mpuCompiler --version`, `ruhmi onnxTools --version` | `Ruhmi 3.0-rc1 (<build>)`, then one line per script of the tool | **The release** and the build; quote the first line when you ask for help. The version numbers of the scripts below it (for example `ruhmi_mpu.sh 3.0.2`) belong to the scripts: they are not tied to each other or to the release. |
| `ruhmi --version` | `ruhmi V<major>.<minor>` (for example `V3.1`) | The version of the launcher program, which all registered tools share. It is not the release. |

The build in the first line says what the files are: **release** (the archive of the release, nothing changed), **snapshot** (made from changed or later files: not the release) or **prerelease** (the release is not tagged yet).

**Inspect licenses (the `ruhmi` launcher):** Use `ruhmi --list-licenses` for all registered tools, or `ruhmi mpuCompiler --list-licenses` and `ruhmi onnxTools --list-licenses` for individual plugins. The launcher also supports `ruhmi --list-licenses --format tsv` for machine-readable output. See the [example license listing](license_listing_example.md). These reports reflect installed source declarations and package metadata; they are informational, **not a legal review**. The top-level option is `--list-licenses`, not `--license`.

```bash
ruhmi --list
ruhmi mpuCompiler --help
ruhmi onnxTools --help
ruhmi mpuCompiler --check
ruhmi onnxTools --check
ruhmi onnxTools --list
```

If `ruhmi` is not on `PATH`, invoke `~/.local/bin/ruhmi` or inspect the installation's launcher configuration. The `--list` command of ONNX Tools shows which helper executables are available.

**Expected verification results:**

| Command | Successful result | If it fails |
|---|---|---|
| `ruhmi --list` | Both `mpuCompiler` and `onnxTools` appear in the registered plugin list. | Check launcher registration and `~/.local/bin` on `PATH`. |
| `ruhmi mpuCompiler --help` | MPU command usage and script options appear without an error. | Check MPU plugin installation and registration. |
| `ruhmi onnxTools --help` | ONNX wrapper usage appears without an error. | Check ONNX plugin installation and registration. |
| `ruhmi mpuCompiler --check` | Environment verification completes without missing required packages. | Review the reported Python/package errors. |
| `ruhmi onnxTools --check` | ONNX environment verification completes without missing required packages. | Review the reported dependencies and virtual environment. |
| `ruhmi onnxTools --list` | Installed helper executables are listed as available. | If tools are marked missing, repair the ONNX environment before conversion. |

**Verification levels:**

1. **Launcher:** `--list` and `--help` confirm registration and command discovery.
2. **Environment:** each plugin's `--check` verifies its installed Python environment and required packages.
3. **Functional workflow:** run an actual ONNX conversion or Vela compilation using a known-good model and inspect the outputs.
4. **Target validation:** run the model on the RZ/G3E target and measure correctness, CPU/NPU coverage and performance.

The first two levels do not establish levels 3 or 4. A successful `--help` is not proof of working conversion or NPU compilation.

## 4. MPU tool: script usage

The MPU plugin runs the Python scripts with its own virtual environment:

```bash
ruhmi mpuCompiler --list
ruhmi mpuCompiler mpu_make_calibration_data.py --help
ruhmi mpuCompiler mpu_generate_model_data.py --help
```

**Calibration from images:**

```bash
ruhmi mpuCompiler mpu_make_calibration_data.py images ./pictures ./calibration \
  --model ./model_fp32.tflite --range 0 255
```

**Synthetic calibration (workflow test):**

```bash
ruhmi mpuCompiler mpu_make_calibration_data.py random ./calibration_random \
  --model ./model_fp32.tflite --range -1 1 --count 20
```

The input range and preprocessing must match the model's training/inference requirements. Synthetic data does not establish quantization accuracy.

**Compile an already quantized INT8 model:**

```bash
ruhmi mpuCompiler mpu_generate_model_data.py ./model_int8.tflite ./output_int8
```

**Quantize a floating-point TFLite model, then compile for Ethos-U55:**

```bash
ruhmi mpuCompiler mpu_generate_model_data.py --quantize \
  --calib-data ./calibration ./model_fp32.tflite ./output_quantized
```

**Inspect a model:**

```bash
ruhmi mpuCompiler mpu_generate_model_data.py --describe ./model_int8.tflite
```

**Application examples with their models and test data:**

```bash
ruhmi mpuCompiler examples get all --type source --output <existing folder>
```

This command downloads external model assets; check their individual licenses. Compilation outputs include `config.yaml`, `manifest.json`, `generate.log`, Vela-compiled model files and reference input/output binaries. Vela reports should be inspected for operators that remain on the CPU.

## 5. ONNX Tools: onnx2tf and helper programs

**Third-party software:** `ruhmi onnxTools` wraps independently developed converters. See [ONNX Tools licensing, usage and FAQ](ONNX_TOOLS.md) and [ONNX-to-TFLite conversion best practices](ONNX_TO_TFLITE_BEST_PRACTICES.md).

The ONNX plugin wraps **third-party executables** installed by pip in a separate virtual environment. Its wrapper runs conversion tools on the CPU by default. Commands are forwarded to the selected executable:

```bash
ruhmi onnxTools --list
ruhmi onnxTools onnx2tf -h
ruhmi onnxTools onnxsim -h
ruhmi onnxTools json2onnx -h
ruhmi onnxTools onnx2json -h
```

| Tool / family | Purpose |
|---|---|
| `onnx2tf` | Convert an ONNX graph to TensorFlow/TFLite-related output formats; options depend on the installed onnx2tf version. |
| `onnxsim` | Simplify ONNX graphs, often before conversion. |
| `onnx2json`, `json2onnx` | Convert ONNX graphs to/from JSON representations. |
| `sam4onnx`, `sbi4onnx`, `scc4onnx`, `scs4onnx`, `sde4onnx`, `sed4onnx` | ONNX graph processing helpers from simple-onnx-processing-tools. |
| `sio4onnx`, `sit4onnx`, `sna4onnx`, `snc4onnx`, `snd4onnx`, `sne4onnx`, `sng4onnx` | Additional graph editing/inspection helpers. |
| `soa4onnx`, `soc4onnx`, `sod4onnx`, `sog4onnx`, `son2onnx`, `sor4onnx`, `spo4onnx`, `ssc4onnx`, `ssi4onnx`, `svs4onnx` | Additional specialized ONNX transformation helpers. |
| `tflite_convert` | TensorFlow Lite conversion CLI installed with the ONNX environment. |

**Choose a helper by the actual model problem:**

- **Conversion:** Use `onnx2tf` when the ONNX model must be converted for a TensorFlow/TFLite workflow. Check conversion outputs before compiling.
- **Simplification:** Try `onnxsim` to simplify the graph before conversion when the original graph is unnecessarily complex.
- **Representation/inspection:** `onnx2json` and `json2onnx` support JSON interchange for inspection or editing workflows.
- **Specialized graph editing:** The `s*4onnx` helpers operate on particular graph, tensor, node, or shape transformations. Select a specific helper only after reading its `-h` description and understanding the required graph change. They are not a mandatory sequence.
- **TensorFlow Lite conversion:** `tflite_convert` is a separate converter, not an Ethos-U55 Vela compiler.

**Representative helper selection** (verify the exact options with `-h` on the installed version):

| Need | Tool | Typical use |
|---|---|---|
| Convert a model | `onnx2tf` | Produce TensorFlow/TFLite-related artifacts from an ONNX model. |
| Simplify a graph | `onnxsim` | Reduce redundant graph operations before conversion. |
| Inspect or edit via JSON | `onnx2json`, `json2onnx` | Export or reconstruct a graph in JSON form. |
| Investigate a particular graph, tensor, node or shape issue | `s*4onnx` helpers | Choose the specific executable from `--list`, then read its `-h` description before changing the graph. |
| Convert TensorFlow artifacts | `tflite_convert` | Use TensorFlow's TFLite converter; this does not compile for Ethos-U55. |

**Practical order:** start with `onnx2tf`; if conversion fails because of an ONNX graph issue, inspect the model, optionally try `onnxsim`, and only then use a targeted graph-editing helper. There is no universal sequence of `s*4onnx` helpers. Their individual behavior is version-specific, so this guide deliberately does not assign unverified actions to each executable.

This is a grouped overview, **not a promise that every helper is appropriate for every model**. Use `ruhmi onnxTools --list` for the complete installed list and `<tool> -h` for exact supported arguments.

**Example ONNX simplification:**

```bash
ruhmi onnxTools onnxsim ./model.onnx ./model_simplified.onnx
```

**Example ONNX to TensorFlow conversion:**

```bash
ruhmi onnxTools onnx2tf -i ./model_simplified.onnx -o ./converted_model
```

Depending on the installed onnx2tf release and conversion options, output may include TensorFlow SavedModel and/or TFLite artifacts. Check the actual output files and model input/output signatures before passing a `.tflite` file to the MPU compiler. Conversion is not equivalent to quantization or Ethos-U55 compilation.

The underlying helper suite is documented by the upstream [onnx2tf](https://github.com/PINTO0309/onnx2tf) and [simple-onnx-processing-tools](https://github.com/PINTO0309/simple-onnx-processing-tools) projects.

## 6. Typical model workflow

1. Obtain or export an ONNX model and inspect its inputs and outputs.
2. Optionally simplify or modify the ONNX graph with `onnxsim` or another helper.
3. Convert the ONNX model with `onnx2tf`; select and inspect a suitable TFLite output.
4. If the model is floating-point, create representative calibration samples with `mpu_make_calibration_data.py`.
5. Quantize and compile with `mpu_generate_model_data.py`, or compile an already quantized INT8 model.
6. Inspect Vela's CPU/NPU operator reporting and validate inference on the RZ/G3E target.

## 7. Maintenance and troubleshooting

- `ruhmi --list`: verify plugin registration.
- `ruhmi mpuCompiler --check` and `ruhmi onnxTools --check`: verify their environments without changing them.
- `ruhmi onnxTools --list`: identify missing conversion executables.
- Rerunning an installer can update an earlier installation; read the confirmation prompt.
- The MPU plugin's local script copies can be obtained with `ruhmi mpuCompiler --get-scripts` for project-specific customization.
- Do not mix the MPU and ONNX Python virtual environments. Their Python and dependency requirements can differ.
- Use the matching plugin's own `--help` for supported maintenance options.

### Update

Run a newer installer of the same tool. It asks before it updates an earlier installation and keeps its virtual environment (`.venv`) and its `log` folder.

### Uninstall

```bash
~/.local/share/renesas/ruhmi/ruhmi-mpu-tfl-u55/ruhmi_uninstall.sh      # asks first, --yes to confirm
~/.local/share/renesas/ruhmi/ruhmi-onnx-tools/ruhmi_uninstall.sh
```

Each script removes the registration of its tool and its whole folder. The `ruhmi` folder itself (the launcher and its registry) stays as long as another tool is registered; after the
last tool it is removed with the launcher link in `~/.local/bin`, but only when that link leads to this launcher. `~/.local/bin` and its parents are never removed. Ubuntu packages that
were installed by apt stay installed.

### What the installers change on your computer

* Files under `~/.local/share/renesas/ruhmi/` (the tools, their virtual environments, the launcher and its registry `cfg/system.cfg`).
* `~/.local/bin/` is created when it is missing, and a link `ruhmi` is placed there when nothing of that name exists (an existing file or link is never replaced, you get a warning).
* Ubuntu packages through `apt`, only those that are missing (Python and its venv package for the version the tool needs).
* **A third-party package source, `ppa:deadsnakes/ppa`**, when Ubuntu has no package for the Python version that a tool needs (for example Python 3.12 on Ubuntu 22.04, or Python 3.10 and 3.12 on Ubuntu 26.04: the checks of the release show both). On a terminal the installer asks first; with `--yes` it does not ask; without a terminal and without `--yes` it refuses and says how to install Python yourself. The uninstall scripts do not remove the source or the Python packages (`sudo add-apt-repository --remove ppa:deadsnakes/ppa` removes the source).
* Python packages from the package index, into the virtual environment of the tool only.

### Behind a proxy, with a mirror, or without internet

The installers have **no offline mode**. Before they install, they look up the package index hosts and stop with a message when one does not resolve (a proxy or firewall in the way),
instead of waiting for minutes per package. `pip` and `apt` use their usual settings for proxies and mirrors (for example `HTTPS_PROXY`, `pip.conf` or `PIP_INDEX_URL`, an apt proxy configuration);
this has not been tested with these installers. On a machine without internet, install on a machine that has it and ask your Renesas contact how to transfer the result.

### Automatic-installation troubleshooting

| Problem | Check |
|---|---|
| `ruhmi: command not found` | Confirm `~/.local/bin` is on `PATH`, reopen the terminal, and check launcher registration. |
| Plugin missing from `ruhmi --list` | Inspect the installer completion output and registration before retrying. |
| `--check` reports missing packages | Check the plugin's own `.venv`, configured Python version, and package-installation errors. |
| ONNX helper marked `not installed` | Run `ruhmi onnxTools --check`; for a missing environment use `ruhmi onnxTools --install`. If the wrapper reports an incomplete or moved virtual environment, inspect `ruhmi onnxTools --install --help` and use `--install --recreate` only after reviewing the effect on that environment. Never install ONNX packages into the MPU virtual environment. |
| Download or APT failure | Check network, repository availability, permissions and the actual installer error. |

For standalone pip/venv, calibration or model-compilation errors, use the [manual troubleshooting table](minimal/README.md#7-troubleshooting).

## 8. Manual installation and licensing

For standalone installation of the two MPU Python scripts, see the **[manual installation guide](minimal/README.md)**.

| Scope | Applicable documentation |
|---|---|
| Self-extracting MPU and ONNX installers | [Original installer license notices](licenses/) |
| Standalone MPU Python scripts | [Licensing guide](minimal/LICENSES.md) and [Apache License 2.0 text](minimal/LICENSE-Apache-2.0.txt) |
| Dependencies installed through pip | Their respective third-party licenses; review the installed package inventory before redistribution. |
| Downloaded example models | Each model's original license and usage conditions. |

The original installer notices must be retained. No Python wheels or model weights are bundled in this ZIP.
