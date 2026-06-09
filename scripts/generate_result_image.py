#!/usr/bin/env python3
import matplotlib.pyplot as plt
import pandas as pd
import os

def main():
    data = {
        'Metric (Tiêu chí)': ['Recall@5', 'nDCG@5', 'Context Recall', 'Answer Relevancy', 'Faithfulness'],
        'Score (0.0 - 1.0)': ['0.9000', '0.8920', '0.7266', '0.6086', '0.5470'],
        'Percentage': ['90.0%', '89.2%', '72.7%', '60.9%', '54.7%']
    }
    
    df = pd.DataFrame(data)
    
    # Tạo figure
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.axis('tight')
    ax.axis('off')
    
    # Tạo table
    table = ax.table(
        cellText=df.values, 
        colLabels=df.columns, 
        loc='center', 
        cellLoc='center',
        bbox=[0, 0, 1, 1]
    )
    
    # Tùy chỉnh font size
    table.auto_set_font_size(False)
    table.set_fontsize(14)
    
    # Trang trí table
    for key, cell in table.get_celld().items():
        cell.set_edgecolor('#d1d5db')
        if key[0] == 0:
            # Header
            cell.set_facecolor('#2563eb')
            cell.set_text_props(color='white', weight='bold', fontsize=15)
        else:
            # Row màu xen kẽ
            if key[0] % 2 == 0:
                cell.set_facecolor('#f3f4f6')
            else:
                cell.set_facecolor('white')
            
            # Cột đầu tiên in đậm
            if key[1] == 0:
                cell.set_text_props(weight='bold', color='#1f2937')
    
    plt.title('Kết quả Đánh giá RAG trên Dataset ViQuAD (Top-K = 5)', 
              fontsize=18, pad=20, weight='bold', color='#111827')
              
    out_path = os.path.join(os.path.dirname(__file__), '../evaluation_results.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    print(f"✅ Đã xuất ảnh kết quả thành công tại: {os.path.abspath(out_path)}")

if __name__ == '__main__':
    main()
