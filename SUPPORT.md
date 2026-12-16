[<- RUHMI V3.0](README.md)  
# Getting help

## Check your installation first

```bash
ruhmi --list                         # both tools are registered: mpuCompiler and onnxTools
ruhmi mpuCompiler --check            # the Python environment of the MPU tool is complete
ruhmi onnxTools --check              # the same for the ONNX tools
ruhmi mpuCompiler --version          # Ruhmi version, build, version of every script
```

The troubleshooting tables are in [Installation, section 7](install/README.md#7-maintenance-and-troubleshooting), in the README of each tool (`~/.local/share/renesas/ruhmi/<tool>/README.md`) and, for the
standalone scripts, in [Standalone tools](install/minimal/README.md#7-troubleshooting).

## Report a problem

Report it through the channel from which you got this package (for example the issue tracker of its repository). Add:

* the output of `ruhmi mpuCompiler --version` (or `ruhmi onnxTools --version`) and of the `--check` command above;
* the Ubuntu version (`lsb_release -d`) and the exact command line with its output;
* for a compile run: `generate.log` and `manifest.json` of the output folder, and `vela_report.txt` and `model.json` of the model that failed;
* if the model cannot be shared: the output of `ruhmi mpuCompiler mpu_generate_model_data.py --describe model.tflite`;
* for a conversion: the ONNX opset and the size of the model.

A build that says `snapshot` or `-dirty` in `--version` is not a release; say which installer file you used.
