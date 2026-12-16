# ONNX Tools: third-party software, licensing and support

[Installation](README.md) | [Conversion best practices](ONNX_TO_TFLITE_BEST_PRACTICES.md)

## Ownership and scope

`ruhmi onnxTools` is a Renesas integration and launcher wrapper. The ONNX converters and graph-processing programs it invokes are independently developed **third-party tools, not Renesas-developed converters**. Renesas packaging does not imply upstream endorsement, guaranteed conversion, or a commitment to fix third-party defects. Supported commands depend on the installed version; inspect `ruhmi onnxTools --list` and each tool's `-h`.

## Original projects and licenses

| Tool | Upstream | Licensing reference |
|---|---|---|
| onnx2tf | [PINTO0309/onnx2tf](https://github.com/PINTO0309/onnx2tf) | [MIT LICENSE](https://github.com/PINTO0309/onnx2tf/blob/main/LICENSE) **and** [LICENSE_onnx-tensorflow](https://github.com/PINTO0309/onnx2tf/blob/main/LICENSE_onnx-tensorflow) (Apache-2.0 / ONNX-Tensorflow-origin material, with relevant copyright notices) |
| PINTO ONNX helpers | [simple-onnx-processing-tools](https://github.com/PINTO0309/simple-onnx-processing-tools) | [MIT LICENSE](https://github.com/PINTO0309/simple-onnx-processing-tools/blob/main/LICENSE); check individual tools and dependencies |
| onnxsim | [ONNX Simplifier](https://github.com/daquexian/onnx-simplifier) | Check the exact installed release and its notices |

**Do not describe the entire ONNX dependency collection as MIT-only.** The `onnx2tf` additional notice is distinct from its main MIT license. For software actually redistributed (such as wheels, bundled source, or modified components), retain applicable license texts, copyright notices, and modification notices; an upstream link alone may be insufficient. If the installer instead downloads dependencies from package indexes, review its actual payload and installed dependency inventory before making redistribution claims. Renesas wrapper licensing is separate. This guide is not a complete OSS clearance.

## Usage

```sh
ruhmi onnxTools --check
ruhmi onnxTools --list
ruhmi onnxTools onnx2tf -h
ruhmi onnxTools onnxsim -h
```

For versions supporting the options, convert on a copy of the model:

```sh
ruhmi onnxTools onnx2tf -i ./model.onnx -o ./converted
```

The wrapper does not itself establish correct tensor layouts, numerical accuracy, INT8 quantization, Vela compatibility or NPU delegation. Follow the [conversion and validation guide](ONNX_TO_TFLITE_BEST_PRACTICES.md).

## Troubleshooting FAQ

- **Launcher missing:** Check installation, `PATH`, `ruhmi --list`, and `ruhmi onnxTools --check`.
- **Helper missing from `--list`:** Not every upstream PINTO utility is bundled. Check installed tools before following upstream examples.
- **Unknown parameter:** Compare the installed tool's `-h` and version with the upstream documentation. Do not assume latest flags work.
- **Dependency conflicts:** Preserve logs, check the managed ONNX virtual environment and Python version. Do not modify the MPU environment or perform unreviewed global pip upgrades.
- **Unsupported ONNX operator:** Validate the original ONNX model, isolate the failing node, consult upstream issues, and only modify a copy.
- **Converted output differs:** Check input range, layout, channel order, quantization, output order and postprocessing. Compare numerical outputs, not just exit codes.
- **No Ethos-U55 acceleration:** Examine Vela operator mapping and runtime delegated-node count; successful conversion is not proof of NPU use.
- **Where to report problems:** Renesas support should triage wrapper/installation/integration issues under the applicable support agreement. Converter implementation defects belong to the independent upstream project; do not promise upstream fixes. Do not upload confidential models to public issue trackers.

Users remain responsible for validating converted models and checking rights to their weights and data. Third-party licenses and applicable Renesas support terms govern; this README does not create new warranties or support commitments.
