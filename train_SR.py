import torch
import numpy as np
import time
import torch.optim as optim
from torch.utils.data import DataLoader
from model.SR import SRNet, compute_sr
from dataset import TrainDataset, TestDataset
import math


def PSNR(img1, img2):
    # Always compute in float: doing (uint8 - uint8) ** 2 wraps around modulo
    # 256 and produced bogus PSNR values (~861 dB) in the original code.
    img1 = np.asarray(img1, dtype=np.float64)
    img2 = np.asarray(img2, dtype=np.float64)
    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return 100.0
    pixel_max = 255.0
    return 20 * math.log10(pixel_max / math.sqrt(mse))


def test(model, dataloader, device):
    model.eval()
    psnrs = []
    with torch.no_grad():
        for inputs in dataloader:
            hr, lr = inputs[0], inputs[1]
            hr = hr.to(device)
            lr = lr.to(device)

            sr = torch.cat(
                [compute_sr(model, lr[:, c:c + 1, :, :]) for c in range(3)],
                dim=1,
            )
            b, c, h, w = sr.shape
            # Keep HR aligned instead of resizing it to the SR shape.
            hr = hr[:, :, :h, :w]
            for number in range(b):
                img_sr = sr[number].clamp(0, 1).mul(255)
                img_sr = img_sr.detach().cpu().numpy()
                img_hr = hr[number].mul(255).detach().cpu().numpy()
                psnrs.append(PSNR(img_sr, img_hr))
    model.train()
    return float(np.mean(psnrs)) if psnrs else 0.0


if __name__ == "__main__":
    from matplotlib import pyplot as plt

    batch_size = 32
    iteration = 2e5
    scale = 4  # 放大的倍数
    size = 48  # 裁剪的大小
    train_path = "DIV2K_train/DIV2K_train.h5"
    test_path = "Set14_test/Set14_test.h5"

    sr_model = SRNet(r=scale)
    train_dataset = TrainDataset(train_path, size, scale)
    train_dataloader = DataLoader(train_dataset,
                                  batch_size=batch_size,
                                  num_workers=0,
                                  shuffle=True)
    test_dataset = TestDataset(test_path, size, scale)
    test_dataloader = DataLoader(test_dataset,
                                 batch_size=1,
                                 num_workers=0,
                                 shuffle=False)

    lr = 0.0004
    loss_func = torch.nn.MSELoss()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    optimizer = optim.Adam(sr_model.parameters(), lr=lr)
    sr_model = sr_model.to(device)

    print_interval = 1000
    step = 0
    all_psnr = []
    all_loss = []
    best_psnr = -float('inf')

    status = True
    while status:
        for item, inputs in enumerate(train_dataloader):
            sr_model.train()
            start_time = time.time()
            hr, lr = inputs[-1][0], inputs[-1][1]
            # print(hr.shape)
            # torch.Size([32, 3, 192, 192])
            # print(lr.shape)
            # torch.Size([32, 3, 48, 48])
            hr = hr.to(device)
            lr = lr.to(device)

            # 三个通道单独处理
            lr_channel1 = lr[:, 0:1, :, :]
            lr_channel2 = lr[:, 1:2, :, :]
            lr_channel3 = lr[:, 2:3, :, :]
            # print(lr_channel1.shape)
            # torch.Size([32, 1, 48, 48])
            sr_channel1 = compute_sr(sr_model, lr_channel1)
            # print(sr_channel1.shape)
            # torch.Size([32, 1, 192, 192])
            sr_channel2 = compute_sr(sr_model, lr_channel2)
            sr_channel3 = compute_sr(sr_model, lr_channel3)

            # 将每个通道重新合并起来
            sr = torch.cat((sr_channel1, sr_channel2, sr_channel3), dim=1)

            loss = loss_func(sr, hr)
            all_loss.append(loss.item())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            step = step + 1
            save_dict_path = 'best.pth'
            if step % print_interval == 0:
                psnr = test(sr_model, test_dataloader, device)
                all_psnr.append(psnr)
                if psnr > best_psnr:
                    best_psnr = psnr
                    torch.save(sr_model.state_dict(), save_dict_path)
                print("psnr: ", str(psnr))

            end_time = time.time()

            print(str(step), "/", str(iteration), "loss:", str(loss.item()))
            print("time costing: ", str(end_time - start_time))

            if step >= iteration:
                status = False
                break

    plt.subplot(1, 2, 1)
    plt.plot(all_loss)
    plt.title("train loss")
    plt.xlabel('iteration')
    plt.ylabel("MSE loss")
    plt.savefig('SRtrainloss.png')
    plt.subplot(1, 2, 2)
    plt.plot(all_psnr)
    plt.xlabel('iteration x 100')
    plt.title("test psnr")
    plt.ylabel("PSNR")
    plt.savefig('SRtest.png')

    print(all_psnr)
