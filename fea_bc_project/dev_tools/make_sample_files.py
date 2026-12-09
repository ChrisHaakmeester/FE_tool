"""DEVELOPMENT ONLY: writes the demo mesh files into examples/meshes/ .   python dev_tools/make_sample_files.py"""
import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "dev_tools"))
from fea_bc import save_mesh
from sample_meshes import l_bracket, beam

out = ROOT / "examples" / "meshes"
out.mkdir(parents=True, exist_ok=True)
save_mesh(l_bracket(), out / "l_bracket.npz")
save_mesh(beam(), out / "beam.npz")
print("wrote", sorted(p.name for p in out.iterdir()))
