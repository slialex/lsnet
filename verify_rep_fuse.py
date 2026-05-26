import argparse

import torch

from model.lsnet import RepVGGDW, RepVGGDW_Enhanced


def check_module(module_cls, channels, height, width, device, atol,
                 name=None, **kwargs):
    module = module_cls(channels, **kwargs).to(device).eval()
    x = torch.randn(2, channels, height, width, device=device)

    with torch.inference_mode():
        y_ref = module(x)
        fused = module.fuse().to(device).eval()
        y_fused = fused(x)

    max_diff = (y_ref - y_fused).abs().max().item()
    ok = max_diff < atol
    display_name = name or module_cls.__name__
    print(f'{display_name}: max_diff={max_diff:.8g}, atol={atol}, ok={ok}')
    return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--channels', default=64, type=int)
    parser.add_argument('--height', default=56, type=int)
    parser.add_argument('--width', default=56, type=int)
    parser.add_argument('--atol', default=1e-5, type=float)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    torch.manual_seed(0)
    checks = [
        check_module(RepVGGDW, args.channels, args.height, args.width, args.device, args.atol),
        check_module(RepVGGDW_Enhanced, args.channels, args.height, args.width, args.device, args.atol),
        check_module(
            RepVGGDW_Enhanced, args.channels, args.height, args.width,
            args.device, args.atol, name='RepVGGDW_EnhancedZero',
            conv5_bn_weight_init=0
        ),
    ]
    if not all(checks):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
