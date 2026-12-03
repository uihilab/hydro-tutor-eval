import json, sys
from pathlib import Path
import onnx
from onnx.external_data_helper import set_external_data, uses_external_data

CHUNK = 500 * 2**20

for src in map(Path, sys.argv[1:]):
    model = onnx.load(str(src / "model.onnx"), load_external_data=True)
    dst = src.parent / (src.name.replace("_q4", "").replace("_fp16", "") + "_web")
    dst.mkdir(exist_ok=True)
    for f in dst.glob("model.onnx.data*"):
        f.unlink()
    files, k, used, fh = [], -1, CHUNK, None
    tensors = [t for t in model.graph.initializer] + [a.t for n in model.graph.node for a in n.attribute if a.HasField("t")]
    for t in tensors:
        raw = t.raw_data
        if len(raw) < 1024:
            continue
        if used + len(raw) > CHUNK and used > 0:
            if fh:
                fh.close()
            k, used = k + 1, 0
            name = f"model.onnx.data.{k}"
            files.append(name)
            fh = open(dst / name, "wb")
        set_external_data(t, location=files[-1], offset=used, length=len(raw))
        fh.write(raw)
        used += len(raw)
        t.ClearField("raw_data")
        t.data_location = onnx.TensorProto.EXTERNAL
    if fh:
        fh.close()
    onnx.save(model, str(dst / "model.onnx"))
    sizes = [(dst / f).stat().st_size for f in files]
    (dst / "files.json").write_text(json.dumps({"data": files, "bytes": sizes}))
    print(f"{src.name} -> {dst.name}: {len(files)} chunks, largest {max(sizes) / 2**20:.0f} MB, graph {(dst / 'model.onnx').stat().st_size / 2**20:.1f} MB", flush=True)
    del model
