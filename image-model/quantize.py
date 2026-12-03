import sys, time
from pathlib import Path
import onnx
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

for d in map(Path, sys.argv[1:]):
    t = time.time()
    model = onnx.load(str(d / "model.onnx"), load_external_data=True)
    q = MatMulNBitsQuantizer(model, block_size=32, is_symmetric=True, accuracy_level=4)
    q.process()
    out = d.parent / f"{d.name}_q4"
    out.mkdir(exist_ok=True)
    q.model.save_model_to_file(str(out / "model.onnx"), use_external_data_format=True)
    size = sum(f.stat().st_size for f in out.iterdir()) / 2**30
    print(f"{d.name}: {size:.2f} GB in {time.time() - t:.0f}s", flush=True)
    del model, q
