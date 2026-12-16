[<- Standalone tools](./README.md) | [RUHMI V3.0](../../README.md)  
# Licensing information

## Standalone Python tools

`mpu_generate_model_data.py` and `mpu_make_calibration_data.py` declare `SPDX-License-Identifier: Apache-2.0` and Renesas Electronics Corp. copyright notices. The full Apache License, Version 2.0 is reproduced in [`LICENSE-Apache-2.0.txt`](LICENSE-Apache-2.0.txt). Preserve the source headers when redistributing these scripts.

## Bundled RUHMI self-extracting installers

The two `*_setup.sh` files in `../` carry their own embedded license/notice information. **They are not licensed solely by the Apache license above.** Their embedded license screens describe a Renesas Open License, Apache-2.0 for specified components, BSD-3-Clause for specified ONNX tools, and Makeself licensing. The original installers have not been altered. Consult the embedded license information before redistribution or use.

## External dependencies and models

Python dependencies listed in `requirements-mpu*.txt` are installed separately using pip; their wheels are **not** bundled here. Each dependency has its own license and distribution conditions. The installers' embedded notice states that they download third-party packages and generate a third-party package license list when used. This standalone venv procedure does not generate that list automatically. No AI model weights or labels are included. Verify licenses for any models or other artifacts added to a customer distribution.

The configuration files and generated illustrations have not been independently classified under a definitive license by this review; confirm their redistribution status with the release owner before external publication.
