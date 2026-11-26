import cv2
import numpy as np
import torch
import torch.nn as siniragi

MODEL_YOLU = "ultravision-best.pth"
BOYUT = 128
GUVEN_ESIGI = 0.50  # 0.0 ile 1.0 arası varlık olasılığı eşiği
KAMERA_ID = 0

COCO_SINIFLARI = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
    "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
]


class muhtisimmodel(siniragi.Module):
    def __init__(self, giris, genislemecikis, katmansayisi, branchsayisi, cikis):
        super().__init__()
        self.conv1 = siniragi.Conv2d(3, 16, 3, stride=2, padding=1)
        self.conv2 = siniragi.Conv2d(16, 32, 3, stride=2, padding=1)
        self.conv3 = siniragi.Conv2d(32, 64, 3, stride=2, padding=1)
        self.conv4 = siniragi.Conv2d(64, 128, 3, stride=2, padding=1)
        self.conv5 = siniragi.Conv2d(128, 64, 1)

        self.bugerekliparcami = siniragi.ReLU()
        self.branchler = siniragi.ModuleList()
        self.fusion_weights = siniragi.Parameter(torch.ones(branchsayisi))
        self.residual_weight = siniragi.Parameter(torch.tensor(1.0))

        for branch in range(branchsayisi):
            katmanlar = siniragi.ModuleList()
            neuroncountin = giris
            neuroncountout = genislemecikis

            for i in range(katmansayisi):
                katmanlar.append(siniragi.Linear(neuroncountin, neuroncountout))
                if i == katmansayisi - 1:
                    break
                else:
                    neuroncountin = neuroncountout
                    neuroncountout = neuroncountout * 2

            for i in range(katmansayisi):
                if i == katmansayisi - 1:
                    neuroncountin = neuroncountout
                    neuroncountout //= 2
                    neuroncountoutson = neuroncountout
                else:
                    neuroncountin = neuroncountout
                    neuroncountout //= 2

                katmanlar.append(siniragi.Linear(neuroncountin, neuroncountout))

            self.branchler.append(katmanlar)

        heads = 4
        while neuroncountoutson % heads != 0 and heads > 1:
            heads //= 2
        self.attention = siniragi.MultiheadAttention(embed_dim=neuroncountoutson, num_heads=heads, batch_first=True)
        self.output1 = siniragi.Linear(neuroncountoutson, cikis)

    def forward(self, x):
        x = self.bugerekliparcami(self.conv1(x))
        x = self.bugerekliparcami(self.conv2(x))
        x = self.bugerekliparcami(self.conv3(x))
        x = self.bugerekliparcami(self.conv4(x))
        x = self.bugerekliparcami(self.conv5(x))
        x = x.flatten(start_dim=1)

        ilkx = x
        branchciktilari = []

        for katmanlar in self.branchler:
            x = ilkx
            for katmannum, katman in enumerate(katmanlar):
                x = katman(x)
                if katmannum != len(katmanlar) - 1:
                    x = self.bugerekliparcami(x)
            branchciktilari.append(x)

        branchciktilari = torch.stack(branchciktilari, dim=1)
        attended, _ = self.attention(branchciktilari, branchciktilari, branchciktilari)
        weights = torch.softmax(self.fusion_weights, dim=0)
        fused = (attended + self.residual_weight * branchciktilari)
        fused = fused * weights.view(1, -1, 1)
        fused = fused.sum(dim=1)
        fused = self.output1(fused)
        return fused


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = muhtisimmodel(4096, 128, 2, 3, 1700).to(device)
    model.load_state_dict(torch.load(MODEL_YOLU, map_location=device))
    model.eval()

    kamera = cv2.VideoCapture(KAMERA_ID)
    if not kamera.isOpened():
        print("Hata: Kamera açılamadı!")
        return

    while True:
        ret, kare = kamera.read()
        if not ret:
            break

        yukseklik, genislik, _ = kare.shape
        rgb_kare = cv2.cvtColor(kare, cv2.COLOR_BGR2RGB)
        kucuk_kare = cv2.resize(rgb_kare, (BOYUT, BOYUT))
        giris_tensor = torch.from_numpy(kucuk_kare.astype(np.float32)).permute(2, 0, 1) / 255.0
        giris_tensor = giris_tensor.unsqueeze(0).to(device)

        with torch.no_grad():
            t = model(giris_tensor).view(20, 85)
            varlik_skorlari = torch.sigmoid(t[:, 0]).cpu().numpy()
            kutular = torch.sigmoid(t[:, 1:5]).cpu().numpy()
            sinif_olasiliklari = torch.softmax(t[:, 5:], dim=-1).cpu().numpy()

        for i in range(20):
            guven = varlik_skorlari[i]
            if guven < GUVEN_ESIGI:
                continue

            sinif_id = int(np.argmax(sinif_olasiliklari[i]))
            sinif_guveni = sinif_olasiliklari[i][sinif_id]
            etiket_adi = COCO_SINIFLARI[sinif_id]

            x1, y1, x2, y2 = kutular[i]
            px1 = int(np.clip(x1 * genislik, 0, genislik - 1))
            py1 = int(np.clip(y1 * yukseklik, 0, yukseklik - 1))
            px2 = int(np.clip(x2 * genislik, 0, genislik - 1))
            py2 = int(np.clip(y2 * yukseklik, 0, yukseklik - 1))

            if px2 - px1 < 5 or py2 - py1 < 5:
                continue

            cv2.rectangle(kare, (px1, py1), (px2, py2), (60, 0, 255), 2)
            etiket_metni = f"{etiket_adi} %{guven*100:.0f}"
            cv2.rectangle(kare, (px1, max(0, py1 - 22)), (px1 + len(etiket_metni) * 9, py1), (60, 0, 255), -1)
            cv2.putText(kare, etiket_metni, (px1 + 3, max(15, py1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.imshow("UltraSight - Canli Kamera", kare)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    kamera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()