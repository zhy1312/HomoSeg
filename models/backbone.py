import torch
from torch import nn
import torch.nn.functional as F

import segmentation_models_pytorch as smp


class Model(nn.Module):
    def __init__(
        self,
        seg_model="",
        backbone="",
        pretrained=False,
        img_size=224,
        class_num=4,
    ):
        super().__init__()
        self.class_num = class_num
        self.img_size = img_size
        build_params = dict(
            arch=seg_model,
            encoder_name=backbone,
            in_channels=3,
            classes=class_num,
            encoder_weights="imagenet" if pretrained else None,
        )
        model = smp.create_model(**build_params)
        self.encoder = model.encoder
        self.decoder = model.decoder
        self.segmentation_head = model.segmentation_head

        # Classification heads for layer2, layer3, layer4
        self.layer2_channels = self.encoder.out_channels[-3]
        self.layer3_channels = self.encoder.out_channels[-2]
        self.layer4_channels = self.encoder.out_channels[-1]

        self.classifier_layer2 = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Conv2d(
                in_channels=self.layer2_channels,
                out_channels=class_num,
                kernel_size=1,
            ),
        )

        self.classifier_layer3 = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Conv2d(
                in_channels=self.layer3_channels,
                out_channels=class_num,
                kernel_size=1,
            ),
        )

        self.classifier_layer4 = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Conv2d(
                in_channels=self.layer4_channels,
                out_channels=class_num,
                kernel_size=1,
            ),
        )

    def forward(self, x):
        features = self.encoder(x)

        decoder_output = self.decoder(*features)
        seg_output = self.segmentation_head(decoder_output)

        # Extract multi-level features
        layer2_feature = features[-3]
        layer3_feature = features[-2]
        layer4_feature = features[-1]
        cam_layer2 = self.classifier_layer2(layer2_feature)
        cam_layer3 = self.classifier_layer3(layer3_feature)
        cam_layer4 = self.classifier_layer4(layer4_feature)

        # Global average pooling for classification
        cls_logits_layer2 = (
            F.adaptive_avg_pool2d(cam_layer2, output_size=1).squeeze(-1).squeeze(-1)
        )
        cls_logits_layer3 = (
            F.adaptive_avg_pool2d(cam_layer3, output_size=1).squeeze(-1).squeeze(-1)
        )
        cls_logits_layer4 = (
            F.adaptive_avg_pool2d(cam_layer4, output_size=1).squeeze(-1).squeeze(-1)
        )

        # Resize CAMs to original image size
        cam_layer2_resized = F.interpolate(
            cam_layer2, size=(self.img_size, self.img_size), mode="bilinear"
        )
        cam_layer3_resized = F.interpolate(
            cam_layer3, size=(self.img_size, self.img_size), mode="bilinear"
        )
        cam_layer4_resized = F.interpolate(
            cam_layer4, size=(self.img_size, self.img_size), mode="bilinear"
        )

        # Average CAM
        avg_cam = (cam_layer2_resized + cam_layer3_resized + cam_layer4_resized) / 3.0
        avg_cls_outputs = (
            cls_logits_layer2 + cls_logits_layer3 + cls_logits_layer4
        ) / 3.0
        cams = {
            "cam_layer2": cam_layer2_resized,
            "cam_layer3": cam_layer3_resized,
            "cam_layer4": cam_layer4_resized,
            "avg_cam": avg_cam,
        }
        cls_outputs = {
            "cls_layer2": cls_logits_layer2,
            "cls_layer3": cls_logits_layer3,
            "cls_layer4": cls_logits_layer4,
            "avg_cls": avg_cls_outputs,
        }

        return seg_output, features, cls_outputs, cams


if __name__ == "__main__":
    model = Model(pretrained=True).cuda()
    model.eval()
    batch_size = 2
    input_tensor = torch.randn(batch_size, 3, 224, 224).cuda()

    seg_output, features, cls_outputs, cams = model(input_tensor)

    for i, feat in enumerate(features):
        print(f"layer{i}: {feat.shape}")

    for layer_name, cls_out in cls_outputs.items():
        print(f"Classification output {layer_name}: {cls_out.shape}")

    for layer_name, cam in cams.items():
        print(f"CAM {layer_name}: {cam.shape}")

    print(f"seg_output: {seg_output.shape}")
