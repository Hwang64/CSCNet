import torch
import argparse
from PIL import Image
import torchvision.transforms as T
from models.generator import CSCGenerator

def test(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model
    gen = CSCGenerator().to(device)
    gen.load_state_dict(torch.load(args.checkpoint, map_location=device))
    gen.eval()

    # Preprocessing
    transform = T.Compose([
        T.Resize((256, 256)),
        T.ToTensor(),
        T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    # Load Inputs
    I_f = transform(Image.open(args.fg).convert('RGB')).unsqueeze(0).to(device)
    I_b = transform(Image.open(args.bg).convert('RGB')).unsqueeze(0).to(device)
    M = T.ToTensor()(T.Resize((256, 256))(Image.open(args.mask).convert('L'))).unsqueeze(0).to(device)

    # Inference
    with torch.no_grad():
        I_s = gen(I_f, I_b, M)
    
    # Post-processing and Save
    I_s = (I_s.squeeze(0).cpu() * 0.5 + 0.5).clamp(0, 1)
    res_img = T.ToPILImage()(I_s)
    res_img.save(args.output)
    print(f"Synthetic image saved to {args.output}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to G_epoch_X.pth')
    parser.add_argument('--fg', type=str, required=True, help='Path to foreground item image')
    parser.add_argument('--bg', type=str, required=True, help='Path to background bag image')
    parser.add_argument('--mask', type=str, required=True, help='Path to foreground mask')
    parser.add_argument('--output', type=str, default='synthetic_result.png')
    args = parser.parse_args()
    test(args)