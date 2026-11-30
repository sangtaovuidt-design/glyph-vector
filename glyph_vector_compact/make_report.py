import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

from metrics import compare,topology


def main():
    root=Path(__file__).resolve().parent;run=root/'run_v3';demo=root/'demo_b'
    train=json.loads((run/'training_summary.json').read_text())
    test=json.loads((run/'evaluation/test_metrics.json').read_text())
    counts=json.loads((demo/'anchor_count_audit.json').read_text())
    b_meta=json.loads((demo/'b_model_v3_compact.json').read_text())
    old=Image.open(demo/'b_v2_previous.png').convert('L')
    new=Image.open(demo/'b_model_v3_compact.png').convert('L')
    source=Image.open(demo/'input_normalized.png').convert('L')
    b_metrics={'old':compare(old,source),'new':compare(new,source),
        'source_topology':topology(source),'old_topology':topology(old),'new_topology':topology(new)}
    (demo/'comparison_metrics.json').write_text(json.dumps(b_metrics,indent=2)+'\n')
    m=test['all_samples']
    report=f'''# Báo cáo fine-tune và tinh gọn điểm neo v3

**Đã fine-tune model và kiểm tra SVG trên toàn bộ {m['count']} ảnh test.**
Chữ b của bạn giảm từ **{counts['old_anchor_count']} xuống {counts['new_anchor_count']} điểm neo**.

## Train tiếp thực tế

- Dùng lại 4.677 ảnh train và 1.166 ảnh validation đã lọc QC; không thêm ảnh b của bạn vào train.
- Bắt đầu từ checkpoint v2 epoch 9. Chạy thêm **{train['additional_epochs_run']} epoch**, chọn epoch bổ sung **{train['best_additional_epoch']}**.
- Thời gian vòng train tiếp: {train['seconds']/60:.2f} phút.
- Validation geometric loss giảm từ {train['parent_val_geometric_loss']:.6f} xuống {train['best_val_geometric_loss']:.6f}.
- Checkpoint được chọn bằng validation geometric loss, với điều kiện IoU mask không thấp hơn checkpoint cha quá 0,2 điểm phần trăm.
- Cấu hình vector được chọn trên 95 ảnh validation thuộc 32 nhóm glyph, không dùng test để chọn cấu hình.
- Bản chọn ưu tiên chất lượng: mất không quá 0,15 điểm phần trăm IoU trung bình và tăng không quá 0,02px khoảng cách biên trên tập calibration.

## So sánh trên test — 256 × 256

| Chỉ số | V2 cũ | V3 mới |
|---|---:|---:|
| Điểm neo trung bình/ảnh | {m['old_anchors']:.2f} | {m['new_anchors']:.2f} |
| IoU so với ảnh sạch gốc | {m['old_iou']*100:.3f}% | {m['new_iou']*100:.3f}% |
| Khoảng cách biên trung bình | {m['old_mean_boundary_distance_px']:.4f}px | {m['new_mean_boundary_distance_px']:.4f}px |
| Ảnh có số vùng nét/lỗ khớp bản gốc ở ngưỡng 128 | {m['old_topology_matches']}/{m['count']} | {m['new_topology_matches']}/{m['count']} |

Điểm neo trung bình giảm **{m['anchor_reduction_percent']:.2f}%**.
IoU thay đổi {m['iou_change_percentage_points']:+.3f} điểm phần trăm; khoảng cách
biên trung bình tăng {m['new_mean_boundary_distance_px']-m['old_mean_boundary_distance_px']:.4f}px.
Đây là mức đánh đổi đo được; không tuyên bố SVG giống hoàn toàn mọi điểm của bản gốc.

Thời gian đánh giá đầy đủ: {test['seconds']/60:.2f} phút. Kết quả từng font, từng
loại ảnh và từng mẫu có trong JSON/CSV. Không có mẫu cần quay về bộ fit cũ:
{m['legacy_fallback_images']}/{m['count']}. Một số mẫu dùng tolerance nhỏ hơn cấu hình
ban đầu theo điều kiện kiểm tra đường biên của chính mạng.

## Chữ b bạn cung cấp

- Đếm trực tiếp từ SVG: **{counts['old_anchor_count']} → {counts['new_anchor_count']} điểm**, giảm **{counts['reduction_percent']:.0f}%**.
- Đầu ra mới có {b_meta['cubic_segments']} đoạn cubic và {b_meta['line_segments']} đoạn thẳng.
- Giữ 2 contour: một đường ngoài và một lỗ chữ; không đếm tay nắm điều khiển vào số điểm neo.
- Khoảng cách biên trung bình so với ảnh đầu vào đã chuẩn hóa: cũ {b_metrics['old']['mean_boundary_distance_px']:.3f}px, mới {b_metrics['new']['mean_boundary_distance_px']:.3f}px.
- IoU so với chính ảnh đầu vào chuẩn hóa: cũ {b_metrics['old']['iou']*100:.3f}%, mới {b_metrics['new']['iou']*100:.3f}%.
  Đây là mức khớp raster, không phải so với một vector gốc được cung cấp độc lập.
- Có lọc {b_meta['filled_single_cell_holes']} lỗ âm cô lập một ô trong trường dự đoán, trước khi tạo đường vector.

Xem `demo_b/anchor_comparison.png`: các chấm xanh là vị trí neo thật của hai file SVG.
File SVG mới có nền trong suốt và chỉ một compound path, không nhúng ảnh, không cần font.

## Phân biệt phần học và phần hình học

CNN đã được cập nhật trọng số bằng target khoảng cách liên tục tính từ vector.
CNN vẫn dự đoán trường đường biên. Sự giảm số điểm chủ yếu đến từ bộ fit Bézier
và tối ưu tay nắm chung sau dự đoán, không phải một decoder học trực tiếp chuỗi
điểm neo gốc. Chưa có bảo đảm khôi phục đúng bộ neo/tay nắm của font.

Kiểm tra mỗi ảnh so SVG ít điểm với cách fit dày của cùng trường dự đoán: IoU
tối thiểu 0,975, khoảng cách biên trung bình tối đa 0,25px, phân vị 99% khoảng
cách biên tối đa 1,5px và số vùng nét/lỗ giống nhau. Các ngưỡng này so với đường
biên của model, không phải bảo đảm sai số tối đa trên vector gốc chưa biết.
'''
    (root/'REFINEMENT_REPORT.md').write_text(report,encoding='utf-8')
    history=[json.loads(line) for line in (run/'history.jsonl').read_text().splitlines()]
    fig,axes=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    epochs=[h['additional_epoch'] for h in history]
    axes[0].plot(epochs,[h['train_geometric_loss'] for h in history],label='Train')
    axes[0].plot(epochs,[h['val_geometric_loss'] for h in history],label='Validation')
    axes[0].axvline(train['best_additional_epoch'],color='gray',linestyle='--',label='Selected checkpoint')
    axes[0].set(xlabel='Additional epoch',ylabel='Continuous geometry loss');axes[0].legend()
    axes[1].bar(['V2','V3'],[m['old_anchors'],m['new_anchors']],color=['#8899aa','#2b6fda'])
    axes[1].set(ylabel='Mean endpoint anchors / test image')
    fig.savefig(run/'refinement_summary.png',dpi=150);plt.close(fig)
    card={'revision':'v3-geometric-finetune + compact G1 curve fitting',
        'architecture':'GlyphBoundaryNet-v2, 3945 parameters',
        'checkpoint':'run_v3/best.pt','weights_sha256':hashlib.sha256((run/'best.pt').read_bytes()).hexdigest(),
        'parent_weights_sha256':hashlib.sha256((root/'parent_v2.pt').read_bytes()).hexdigest(),
        'additional_epochs_run':train['additional_epochs_run'],'best_additional_epoch':train['best_additional_epoch'],
        'test':m,'demo_b':counts,'neural_model_finetuned':True,'direct_anchor_decoder_trained':False,
        'point_reduction_stage':'corner-aware geometric fitter and shared-tangent least-squares optimizer',
        'test_used_for_checkpoint_or_export_setting_selection':False}
    (root/'model_card.json').write_text(json.dumps(card,indent=2)+'\n')
    print(report)


if __name__=='__main__':main()
