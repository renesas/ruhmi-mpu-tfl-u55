# RZ/G3E Application Examples

Two sample applications show how a model that you compiled with `ruhmi mpuCompiler` runs on the Arm Ethos-U55 NPU of the Renesas RZ/G3E: **image classification** and **face detection**.
They are standalone C++ programs that use TensorFlow Lite with the Ethos-U delegate. Each one reads a USB camera, one picture, or a slideshow of a folder, and shows the result on an
HDMI display (through Wayland) or on the console. The examples are not stored in this repository: they come with the compiler, as checked packages: the source with the build files and the
documentation, the prebuilt programs, or both. **No model is included**: you download the models yourself, after you have read their licenses.

## What the examples show

### Image classification

![Rendering of the image classification display: a plain view with text, and a presentation view with the best match, a bar for each of the next matches, the inference time, the frame rate and the accelerator](images/image-classification-overview.png)

The best matches with their percentages, the inference time of the NPU and the frame rate. If the NPU stops answering, the program can fall back to the CPU (`--cpu-fallback`), says so on the display, and tries the NPU again; `--no-npu` runs the model on the CPU on purpose, to compare; `--threads <N|auto>` (default 1) sets how many threads TensorFlow Lite uses for the nodes that run on the CPU. A model that the NPU takes completely is not affected by it.

### Face detection

![Rendering of the face detection display: a plain view with text, and a presentation view with a box and a confidence for each face found, the inference time, the frame rate and the accelerator](images/face-detection-overview.png)

A box and a confidence for every face. With the camera, a face that is lost for a moment keeps its box, dimmed and marked "held". The same NPU failure handling as in image classification. The face model is downloaded from the Emza ModelZoo (see step 2); **it has been run with this example on an RZ/G3E board**: see the row "Validated on the board" of the [release notes](../RELEASE_NOTES.md).

*The pictures are renderings, not screenshots: the font is another one, and the numbers and the picture content are examples. They show how the display looks; they are not a measurement and not a statement about accuracy. The speed of models on the RZ/G3E is in the [Model Benchmark](../docs/MODEL_BENCHMARK.md).*

## What you need

![The setup: a USB camera or an image file and a PC with a serial connection feed the RZ/G3E-EVKIT, which shows the result on an HDMI monitor](images/setup-overview.png)

*The setup of both examples (the drawing is the one of image classification; face detection shows boxes instead of the list).*

- The [RZ/G3E-EVKIT](https://www.renesas.com/en/design-resources/boards-kits/rz-g3e-evkit), a USB camera (for the camera mode) and an HDMI display, and a board image of the matching BSP (from the [RZ/G3E Ethos Support Package | Renesas](https://www.renesas.com/en/software-tool/rzg3e-ethos-support-package#downloads)).
- To build the examples yourself: a 64-bit x86 Ubuntu host (22.04 is the documented one) and the matching Renesas SDK (the documents use `/opt/rz-vlp/5.0.14/`). To only run the prebuilt programs, the runtime package is enough, and no SDK is needed.
- To compile a model: the RUHMI compiler, see the [installation guide](../install/README.md).

## 1. Get the examples

```sh
ruhmi mpuCompiler examples                     # read this first: what the examples are, which package to take, and the steps
ruhmi mpuCompiler examples list                # the applications and the packages that your installation has
ruhmi mpuCompiler examples get all --type runtime --output <existing folder>
```

**Which package?** Take **`runtime`** to run the examples on the board with the prebuilt programs (no SDK needed), **`source`** to build the programs yourself (needs the Renesas SDK), or **`all`**
for both. They differ in one folder: `runtime` has `examples/<application>/bin/` (the programs), `source` has `examples/<application>/source/` (the sources and the build files). The scripts, the
guides and `docs/` are in all three.

**What the command does:** it copies **one package file** (`ruhmi-examples-rzg3e-<type>-<build>.tar.gz`) into the folder, which must exist (without `--output` it is the current folder), after it has
checked the SHA-256 of the package and of every file in it. It extracts nothing, compiles nothing and refuses to overwrite an existing file. It prints the path, and on the error output what to do next
(`--quiet` leaves the next steps out; the launcher still prints its banner and the `.normalend` marker on the standard output, so a script takes the path as the line that ends in `.tar.gz`: `ruhmi mpuCompiler examples get all --type runtime --output <folder> --quiet | grep '\.tar\.gz$'`). **You** unpack the package (take the type that you got):

```sh
cd <existing folder>
tar xzf ruhmi-examples-rzg3e-runtime-*.tar.gz
cd ruhmi-examples/rzg3e
```

Then read `docs/README.md` (the host and the board) and the `README.md` of an application. **No model is inside:** step 2 downloads one and compiles it.

| Folder | Content |
|:---|:---|
| `examples/image-classification/source/` | the application: `README.md`, `CMakeLists.txt`, `common/`, `scripts/`, `docs/` (in the `source` and `all` packages) |
| `examples/face-detection/source/` | the same for face detection |
| `examples/<application>/bin/` | the prebuilt program of the application and `npu_probe` (in the `runtime` and `all` packages) |
| `examples/<application>/scripts/download-third-party-models.sh` | the model download script of the application |
| `examples/<application>/models/README.md` | where the models go |
| `examples/<application>/scripts/check_model.sh` | looks into a model before it is compiled: its inputs and outputs, what the program writes into the input, and whether they are what the application works with |
| `docs/` | host preparation, SD card and board bring-up (`README.md`), `getting_started_tflite_runtime.md`, `BUILD_STAMP` |

Start with `docs/README.md` (host and SDK preparation) and then the `README.md` of the application.

## 2. Get the models

The package contains **no models and no test data**. Each application has its own guide, `docs/MODELS.md`, which is also `examples/<application>/models/README.md`. It explains how to download a model, and how `scripts/prepare_model.sh` compiles it with the RUHMI compiler, names the files as the program expects and makes the package for the board.

| Application | Download | Source of the model |
|:---|:---|:---|
| image classification | `sh scripts/download-third-party-models.sh [--dest DIR]` (a menu; needs Debian/Ubuntu `apt-get`), or `--select "TAGS" --yes` without the menu (`--list` shows the tags) | MobileNet V1, EfficientNet-Lite (Google, LiteRT Community) |
| face detection | `sh scripts/download-third-party-models.sh [--yes] [--dest DIR]` | `yolo-fastest_192_face_v4.tflite` of the [Emza ModelZoo](https://github.com/emza-vs/ModelZoo/tree/master/object_detection), tag v1.0 |

**Every model gets a folder of its own**, named after it, in `model-downloads/` (`model-downloads/efficientnet_lite0_int8/`, `model-downloads/yolo-fastest_192_face_v4/`). A downloaded archive is unpacked into that folder after every entry has been checked (no absolute paths, no `..`, no links, a limited size), and the label file that you select is put into the folders of the models it belongs to. The face detection script checks the download against a pinned SHA-256; it can also download another model (`--url`, `--sha256`, `--output`). RUHMI only provides the download links; the licence terms of the models are those of their publishers.

## 3. Prepare the model for the NPU and the board

One script does it, in the application folder (`examples/image-classification/` or `examples/face-detection/` of the unpacked package):

```sh
# the folder that the download script made for the model (its model file and its label file are found there)
sh scripts/prepare_model.sh --download model-downloads/efficientnet_lite0_int8        # image classification
sh scripts/prepare_model.sh --download model-downloads/yolo-fastest_192_face_v4        # face detection
```

**Look into a model before it is compiled** (or when you want to know whether a model of your own fits): `sh scripts/check_model.sh model-downloads/efficientnet_lite0_int8` (a folder, or a `.tflite` file). It finds the compiler by itself like `prepare_model.sh` (and runs without one), prints the inputs and outputs and what the program writes into the input, and answers `MATCHES` or `DIFFERS` with the list of what differs. It does not run the model and does not decide what the NPU can run: Vela does that when the model is compiled.

**Several models on the board:** every prepared model stays in `models/<name>/`, but the package of a run holds only the model of that run. `sh scripts/prepare_model.sh --package-only` makes one package of all the prepared models (nothing is compiled; `--include <name>,<name>` takes some), and `--include all` adds them to the package of a run. With several models in `models/` the program lists them at the start; `--model <name>` chooses one (a name without a path means `models/<name>` next to `bin/`), and `--list-models` prints the list and exits.

The script (a small wrapper that runs `prepare_model.py` with the Python of the compiler's virtual environment) compiles the model with the RUHMI compiler, puts the result into `models/<name>/` with the names that the program looks for (`model_vela.tflite`, `model.tflite`, `labels_*.txt`), checks the folder name, the tensors and the number of labels, and makes **`target-deploy-<application>.tar.gz`** (program, model, checksums, instructions): copy that file to the board. The name of the application is in the file name and in the folder inside, so the packages of image classification and face detection can be unpacked into the same folder of the board. It needs the installed compiler and the prebuilt program, which the runtime and the combined package have in `bin/`; `--compiler-dir <folder>` names a compiler that is not in the default place. The runtime, the combined and the source package each have a README of their own: the runtime and combined versions leave out everything about building from source. **Predefined values.** For every model that the download script offers, `scripts/model_profiles.json` holds what the publisher says the file expects, the options for the compiler (for a float MobileNet: `--quantize --calib-range -1 1`; none for an INT8 model) and whether the program can feed the model. They are shown, used when you give no options of your own, and listed with their sources in `models/README.md`. **The float EfficientNet-Lite files are marked as not supported:** the program writes the picture bytes unchanged into every EfficientNet-Lite input, so use the INT8 files. This comes from the publishers' model cards and from the source of the program; nothing was measured on a board.

**Calibration of a floating-point model: use pictures.** `--calib-images <folder of pictures>` makes the calibration data with the compiler's `mpu_make_calibration_data.py` and quantizes with them. Without pictures the model is calibrated with random values; it runs, but it can be far less accurate than the float model (in a measurement with five test pictures the result differed on all five), and the script warns about it on the screen, in `PREPARATION.txt` and in the board package. The compiler's own `--calib-data` takes a folder of `.npy` files, not pictures. **No pictures of your own?** The five pictures of the board image (`/usr/share/image-classification/images`) are a minimum: copy them to the computer on which you compile and use them with `--calib-images`. Calibrating with them gave the same top-1 results as the float model on those five pictures; they are also the test pictures, and five is not a recommended size.

**The script shows what it does.** Before it compiles it prints the compiler call with every option and, for a floating-point model, the quantization with the calibration range marked as given by you or as the compiler's default; afterwards it prints what the compiler recorded, the real values that the input and the output stand for (from scale and zero point) and what the program writes into the input, with a `WARNING` when that does not fit. All of it is written to `models/<name>/PREPARATION.txt`, which travels in the package for the board; `--plan` shows the call and stops. A floating-point model is quantized with options after a lone `--`: `-- --quantize --calib-range <MIN> <MAX>`. The range is yours to choose and is not a property of the model family: the guide lists what the program feeds into the input of a MobileNet (0 to 1 or -1 to 1) and of an EfficientNet-Lite (the picture bytes unchanged), and the compiler's own range of -1 to 1 is used only if you accept it with `--default-calib-range`. The guide `models/README.md` of each application has the details and the manual commands. The script has been run on a board with MobileNet V1 1.0 (float and quantized), EfficientNet-Lite0 INT8 and the Emza face model; the other downloadable models (MobileNet V1 0.75, 0.5 and 0.25, EfficientNet-Lite2) have not been run on a board yet.


## 4. Copy the package to the board

The package of step 3 (`target-deploy-<application>.tar.gz`) gets onto the board in one of two ways. Both are described step by step in the guide of each application (*Transfer via an SD card on Ubuntu*, *Transfer over Ethernet (scp)*):

- **SD card:** copy the file onto the root filesystem of the SD card of the board (`/opt/rzg3e-deploy/...`) and boot from it.
- **Ethernet cable and `scp`:** a cable from the host to the board with fixed addresses (for example host `192.168.50.1/24` without a gateway, board `192.168.50.2/24`, set on the serial console with `ip addr add`), then `scp target-deploy-image-classification.tar.gz root@192.168.50.2:` and, on the board, unpack and check it. The network setup of the host and of the board is in `docs/README.md` of the package, section *Network connection between the host and the board*. **On Windows with WSL2** the Ethernet adapter stays in Windows (fixed address, no gateway); WSL2 reaches the board through it.
