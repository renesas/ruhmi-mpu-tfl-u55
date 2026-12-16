# ONNX to TFLite: Best Practices and Troubleshooting

[Installation](README.md) | [Third-party tools and FAQ](ONNX_TOOLS.md)

This guide covers practical conversion with `ruhmi onnxTools` and independent PINTO utilities. Preserve the original ONNX model and run all transformations on copies. Options depend on the installed converter version, not necessarily the latest upstream README.

## 1. Establish a known-good ONNX baseline

### Source-model validation checkpoint

Treat validation as three separate gates: **(1) ONNX checker** for graph/schema validity, **(2) ONNX Runtime execution** with representative inputs, and **(3) reference-output validation** against the authoritative model/task. A graph may pass the checker yet produce incorrect results. Record the opset, fixed/dynamic dimensions, tensor names and preprocessing alongside the reference outputs. If any gate fails, investigate the source export before changing `onnx2tf` parameters.

1. Record source, license, SHA-256, opset, input/output tensor names, shapes, data types and preprocessing.
2. Validate the ONNX model with the ONNX checker and run it with ONNX Runtime on representative, non-confidential inputs. Save reference outputs.
3. Record installed versions with `ruhmi onnxTools --check`, `--list` and `ruhmi onnxTools onnx2tf -h`.
4. Keep original ONNX, modified ONNX, converted TFLite, test data and logs in separate directories.

```sh
ruhmi onnxTools onnx2tf -i ./model.onnx -o ./converted
```

Use this command only if its flags are supported by the installed tool.

## 2. Common conversion traps

| Symptom | Check first | Practical response |
|---|---|---|
| Unexpected input shape | Dynamic axes, batch, input layout | Fix only the required dimensions and revalidate |
| NCHW/NHWC or RGB/BGR mismatch | Input/output contracts and transposes | Correct boundary transforms; avoid double swaps |
| `Resize`, `Pad`, `Slice`, `Gather`, `Concat`, `Split` mismatch | Axis, padding, coordinate semantics, opset | Isolate the operator; compare intermediate tensors |
| Unsupported operator | Exact node and installed converter version | Check upstream fixes before modifying graph |
| INT8 accuracy collapse | Calibration samples, value range, scales and zero-points | Compare float and quantized outputs; check preprocessing |
| Conversion succeeds but model differs | Output order, layout, quantization, postprocessing | Find the first divergent intermediate tensor |

**Batch-size pitfall:** Do not automatically use `-b 1` for a model with already-static dimensions. In an internal RZ/G3E test, this added **132 shape operations** and yielded **76.7% NPU mapping**. Prefer no batch flag for static models; use a supported `-ois` shape override only when necessary, after checking installed help and the graph.

**NPU pitfall:** An FP32 MobileNetV1 compiled and ran but delegated **0 of 31 nodes** to Ethos-U55. Use a supported quantized model (typically INT8 or supported INT16-activation), inspect Vela's operator report and verify actual runtime **nodes delegated**. Do not report CPU-only inference as NPU acceleration.

**Multi-input pitfall:** Some benchmark tools bind input layers by position rather than validating names. Use the TFLite interpreter's input order (`get_input_details()`) to generate flags; incorrect order can silently produce wrong outputs even when the command succeeds.

## 3. Parameter replacement and graph repair

### Safe parameter-replacement procedure

1. Identify the first divergent operator from converter logs or intermediate-tensor comparison; record its exact ONNX node name, operator type and inputs/outputs.
2. Inspect the operator's ONNX semantics, expected axes/layout and constants; check the installed `onnx2tf -h` for supported `-prf` syntax.
3. Compare the proposed JSON change with PINTO's upstream model-specific examples; do not copy an example to a different graph without adapting node names and tensor contracts.
4. Apply **one** minimal change to a copy of the model. Verify the targeted intermediate tensor and the final model outputs before keeping the change.
5. Record the JSON file, converter version, command and new artifact hash. Rerun the full regression set after every adjustment.

### Safe graph/layer replacement procedure

1. Isolate the unsupported or inaccurate subgraph and save representative inputs and reference outputs.
2. Check whether an equivalent supported graph exists; compare shapes, broadcasting, axes, padding, coordinate transforms, rounding and quantization behavior.
3. Replace only the affected nodes on a copy; reconnect graph inputs/outputs without changing the model's external tensor contract.
4. Run ONNX checker and ONNX Runtime on the modified graph; compare intermediate and task-level outputs against the original.
5. Convert again, validate TFLite numerical results, and then check Vela mapping. If equivalence cannot be demonstrated, revert rather than silently changing the model's behavior.

The installed `onnx2tf` version may support a JSON parameter-replacement file (`-prf`). Before authoring one, consult PINTO's [official JSON examples library](https://github.com/PINTO0309/onnx2tf/tree/main/json_samples), including [RetinaFace dynamic-shape replacement](https://github.com/PINTO0309/onnx2tf/blob/main/json_samples/replace_retinaface_dynamic_shape.json) and [InSPyReNet replacement](https://github.com/PINTO0309/onnx2tf/blob/main/json_samples/replace_InSPyReNet.json). These are **model-specific** examples, not universal corrections.

Example template, **not a validated fix for your model**:

```json
{
  "format_version": 1,
  "operations": [
    {"op_name": "/Concat_9", "param_target": "attributes", "param_name": "axis", "values": 2}
  ]
}
```

```sh
ruhmi onnxTools onnx2tf -i ./model.onnx -o ./converted_adjusted -prf ./replacement.json
```

Only change an attribute after confirming the node name and semantics. An incorrect axis or transpose can silently corrupt inference. For layer replacement, use a mathematically equivalent supported subgraph, preserving broadcasting, rounding, shapes and coordinate transformations; not every operator has an equivalent replacement.

## 4. PINTO helper-tool selection

The [simple-onnx-processing-tools collection](https://github.com/PINTO0309/simple-onnx-processing-tools) lists individual projects. Their availability through RUHMI is not guaranteed; check `--list` and each installed tool's help.

| Task | Example tool |
|---|---|
| Change operator attributes/constants | [sam4onnx](https://github.com/PINTO0309/sam4onnx) |
| Correct channel/layout handling | [scc4onnx](https://github.com/PINTO0309/scc4onnx) |
| Add operator or graph output | [sog4onnx](https://github.com/PINTO0309/sog4onnx), [soa4onnx](https://github.com/PINTO0309/soa4onnx) |
| Remove redundant nodes/outputs | [snd4onnx](https://github.com/PINTO0309/snd4onnx), [sod4onnx](https://github.com/PINTO0309/sod4onnx) |
| Infer/modify shape information | [ssi4onnx](https://github.com/PINTO0309/ssi4onnx), [ssc4onnx](https://github.com/PINTO0309/ssc4onnx) |
| Change opset | [soc4onnx](https://github.com/PINTO0309/soc4onnx) |
| Extract failing subgraph | [sne4onnx](https://github.com/PINTO0309/sne4onnx) |
| Simplify graph | [ONNX Simplifier](https://github.com/daquexian/onnx-simplifier) |

Prefer **inspect → isolate → minimal change → validate**. Never delete a failing node merely to silence an error.

## 5. Accuracy acceptance checklist

### Three independent acceptance levels

| Level | Evidence required | Do not infer |
|---|---|---|
| **Conversion correctness** | Same logical inputs; ONNX/TFLite tensor shapes, layouts, quantization and numerical outputs compared | A successful conversion means numerical equivalence |
| **Model/task accuracy** | Representative dataset and model-specific accuracy metric (e.g. classification top-k or detection boxes/mAP) | Small tensor error guarantees acceptable application results |
| **Target deployment** | Vela operator mapping, actual NPU delegation, latency and target-side accuracy | Vela compilation guarantees NPU execution |

Set acceptance thresholds from the model's validated baseline before testing. Keep failure samples and logs. A result at one level does not replace the next level.

### INT8 calibration acceptance

1. Use representative samples with **the same resize, channel order, normalization and value range** as inference; log the range/mean/std used.
2. Confirm sample shapes, data types and batch dimensions match the intended model input.
3. Inspect input/output scales, zero-points, saturation/clipping and the converted operator types; ensure the intended operators are quantized.
4. Compare FP32 and INT8 outputs on a separate validation set, then evaluate task-level accuracy against an agreed threshold.
5. Inspect Vela mapping and verify target execution. Calibration statistics alone do not detect incorrect preprocessing ranges or guarantee accuracy.

1. Run original ONNX and converted TFLite with equivalent logical preprocessing and identical representative inputs.
2. Compare input/output shapes, dtypes, order, layouts and quantization parameters. For quantized tensors use `(integer_value - zero_point) * scale` where applicable.
3. Compare max/mean absolute error, relative error where meaningful, and NaN/Inf occurrence. Relative error is misleading near zero.
4. Compare task outputs: top-1/top-k classification, detection boxes/scores/NMS, or relevant task-specific metrics.
5. If mismatched, locate the first divergent intermediate tensor. Repeat all tests after any graph change.
6. Define model-specific acceptance tolerances before accepting conversion; a successful exit code or one test image is insufficient.
7. Separately validate Vela operator mapping, runtime delegation and accuracy/performance on the RZ/G3E target.

## 6. Additional lessons from upstream user reports

- **Validate source ONNX first:** Invalid metadata can be mistaken for a converter bug. Check ONNX checker and ONNX Runtime before graph repair.
- **INT8 calibration:** Confirm representative samples, input range, channel order, scale/zero-point and operator quantization. See [onnx2tf #942](https://github.com/PINTO0309/onnx2tf/issues/942) for a user-reported quantization mismatch; do not assume the root cause is established.
- **Output differences:** Compare intermediate tensors and model-specific accuracy; see [#685](https://github.com/PINTO0309/onnx2tf/issues/685) and [#790](https://github.com/PINTO0309/onnx2tf/issues/790).
- **Version-specific operator bugs:** Check installed converter version and upstream fixes (e.g. `Resize`) before opset changes or JSON surgery. Avoid unreviewed upgrades of the managed environment.

## 7. FAQ and references

- **Unknown flag:** Use the installed converter's `-h`, not an unrelated upstream release.
- **Replacement JSON has no effect:** Verify the exact node name, schema and installed `-prf` support.
- **Accuracy drops:** Inspect preprocessing and layout first, then intermediate tensors.
- **TFLite works on host but not NPU:** Review Vela report, quantization and target memory/runtime limits.
- **Helper unavailable:** Not every PINTO utility is bundled; inspect `ruhmi onnxTools --list`.
- **Issue reporting:** Use Renesas channels for wrapper/integration issues; consult the original upstream project for independent converter bugs. Do not upload confidential models publicly.

References: [onnx2tf](https://github.com/PINTO0309/onnx2tf), [PINTO helper collection](https://github.com/PINTO0309/simple-onnx-processing-tools), [ONNX operator schemas](https://github.com/onnx/onnx/blob/main/docs/Operators.md), [ONNX Runtime](https://onnxruntime.ai/docs/).

Third-party tools retain their own licenses and limitations. This guidance does not guarantee conversion correctness, model suitability, or NPU compatibility.
