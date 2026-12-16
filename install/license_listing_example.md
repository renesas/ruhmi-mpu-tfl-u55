# RUHMI license listing: example output (V3.1 launcher)

This is an **illustrative excerpt** of `ruhmi --list-licenses` from a Review 9 installation, not a complete dependency inventory or a legal clearance. Package versions, counts, licenses and registrations can change with installation and updates. Run the command on your own host for current information.

```text
ruhmi V3.1 (launcher for registered tools)
Licenses of the registered tools
As declared in the source files and in the package metadata: information, not a legal review.

  mpuCompiler 3.0-rc1
      own files:   Apache-2.0 (41 file(s)); Apache-2.0 AND BSD-3-Clause (1 file(s))
      components:  44 package(s), 3 other

  onnxTools 3.0-rc1
      own files:   Apache-2.0 (24 file(s)); Apache-2.0 AND BSD-3-Clause (1 file(s)); BSD-3-Clause (2 file(s))
      components:  91 package(s), 3 other

Selected entries from the full listing:
  component                  version     license                               used by
  ethos-u-vela               5.2.0       Apache-2.0                            mpuCompiler
  onnx2tf                    2.6.9       MIT                                   onnxTools
  onnxsim                    0.6.5       MIT AND (Apache-2.0 OR BSD-2-Clause)  onnxTools
  namex                      0.1.0       not stated in the package metadata    mpuCompiler, onnxTools
  simple_onnx_processing_tools 1.1.32   MIT License                           onnxTools
```

## How to inspect actual licenses

```sh
ruhmi --list-licenses
ruhmi --list-licenses --format tsv
ruhmi mpuCompiler --list-licenses
ruhmi onnxTools --list-licenses
ruhmi mpuCompiler mpu_generate_model_data.py --list-licenses
ruhmi mpuCompiler mpu_make_calibration_data.py --list-licenses
```

The final two commands inspect individual MPU scripts. The calibration script reports Apache-2.0 for its own source, NumPy as required, and Pillow, TensorFlow and TFLite Runtime as optional dependencies for particular options. For complete text of licenses and notices, inspect the installed tool's `LICENSE`, `license.txt` and `licenses/` directory, including copied third-party notices where present. The `onnx2tf` package metadata reports MIT, while `license.txt` also retains an ONNX-Tensorflow-origin Apache notice; **ONNX-Tensorflow is not reported as an installed package**. A license listing does not establish rights to redistribute model weights, optional downloaded examples or third-party software. Missing metadata is not permission to redistribute.
