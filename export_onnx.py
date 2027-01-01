"""Run once inside a clone of github.com/Rudrabha/Wav2Lip (needs torch and onnx).
Usage: python export_onnx.py wav2lip_gan.pth wav2lip.onnx   (only load checkpoints you trust)"""
import sys, torch
try:
    net = torch.jit.load(sys.argv[1], map_location="cpu")
except RuntimeError:
    from models import Wav2Lip
    ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
    net = Wav2Lip()
    net.load_state_dict({k.replace("module.", ""): v for k, v in ck["state_dict"].items()})
net.eval()
torch.onnx.export(net, (torch.zeros(1, 1, 80, 16), torch.zeros(1, 6, 96, 96)), sys.argv[2],
                  input_names=["mel", "face"], output_names=["out"], opset_version=17, dynamo=False)
