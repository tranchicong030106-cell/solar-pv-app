import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import joblib

st.set_page_config(page_title="Solar PV Fault Detection", layout="wide")
st.title("🔆 Solar PV – Phân Loại Lỗi Module 2")

# ── Màu từng loại lỗi ──
COLOR_MAP = {
    'OK':      '#2ecc71',
    'Sha':     '#3498db',
    'Clear':   '#f39c12',
    'Dir':     '#e74c3c',
    'Dif':     '#9b59b6',
    'Dut_day': '#1abc9c',
    'Num':     '#e67e22',
}

# ── Giải thích loại lỗi ──
LABEL_DESC = {
    'OK':      'Hoạt động bình thường',
    'Sha':     'Che khuất (Shading)',
    'Clear':   'Điều kiện trời quang, hiệu suất thấp',
    'Dir':     'Sai hướng lắp đặt (Direction)',
    'Dif':     'Bức xạ khuếch tán bất thường (Diffuse)',
    'Dut_day': 'Đứt dây hoặc mất kết nối',
    'Num':     'Lỗi số lượng module',
}

@st.cache_data
def load_data():
    df = pd.read_csv('m2_fault_results.csv')
    df['date'] = pd.to_datetime(df['date'])
    return df

@st.cache_resource
def load_model():
    model = joblib.load('decision_tree.pkl')
    le    = joblib.load('label_encoder.pkl')
    return model, le

df       = load_data()
model, le = load_model()

tab1, tab2, tab3 = st.tabs(["📊 Tổng quan", "🔍 Theo PV String", "📅 Theo thời gian"])

# ══════════════════════════════════════════════
# TAB 1 — TỔNG QUAN
# ══════════════════════════════════════════════
with tab1:

    counts = df['label'].value_counts()
    total  = counts.sum()
    pct    = (counts / total * 100).round(1)

    # ── Metric cards ──
    st.subheader("Thống kê nhanh")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tổng mẫu",   f"{total:,}")
    c2.metric("✅ OK",       f"{counts.get('OK', 0):,}")
    c3.metric("⚠️ Có lỗi",  f"{total - counts.get('OK', 0):,}")
    c4.metric("Số loại lỗi", df['label'].nunique())

    st.markdown("---")

    # ── Biểu đồ cột ──
    st.subheader("Phân phối loại lỗi")

    colors = [COLOR_MAP.get(l, '#95a5a6') for l in counts.index]

    fig, ax = plt.subplots(figsize=(9, 4))
    bars = ax.bar(counts.index, counts.values,
                  color=colors, edgecolor='white', linewidth=0.8, width=0.6)

    # Label % phía trên mỗi cột
    for bar, p, v in zip(bars, pct.values, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(counts.values) * 0.015,
            f'{p}%\n({v:,})',
            ha='center', va='bottom', fontsize=9, fontweight='bold', color='#333'
        )

    ax.set_xlabel("Loại lỗi", fontsize=11)
    ax.set_ylabel("Số lần xuất hiện", fontsize=11)
    ax.set_title("Số lần xuất hiện từng loại lỗi trên toàn hệ thống", fontsize=13)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_ylim(0, max(counts.values) * 1.18)

    # Chú thích bên ngoài
    legend_patches = [
        mpatches.Patch(
            color=COLOR_MAP.get(l, '#95a5a6'),
            label=f"{l}  –  {LABEL_DESC.get(l, '')}  ({pct[l]}%)"
        )
        for l in counts.index
    ]
    ax.legend(
        handles=legend_patches,
        bbox_to_anchor=(1.01, 1), loc='upper left',
        fontsize=9, framealpha=0.95, edgecolor='#ccc'
    )

    plt.tight_layout()
    st.pyplot(fig)

    st.markdown("---")

    # ── Bảng thống kê tổng hợp ──
    st.subheader("📋 Bảng thống kê theo loại lỗi")
    summary = pd.DataFrame({
        'Loại lỗi':       counts.index,
        'Mô tả':          [LABEL_DESC.get(l, '') for l in counts.index],
        'Số lần':         counts.values,
        'Tỷ lệ (%)':      pct.values,
    }).reset_index(drop=True)
    st.dataframe(summary, use_container_width=True)

    st.markdown("---")

    # ── Bảng ngày có lỗi ──
    st.subheader("🗓️ Danh sách ngày & PV có lỗi")

    df_fault = df[df['label'] != 'OK'].copy()
    df_fault = df_fault.sort_values(['date', 'string']).reset_index(drop=True)
    df_fault['date'] = df_fault['date'].dt.strftime('%Y-%m-%d')

    col_filter1, col_filter2 = st.columns(2)
    with col_filter1:
        fault_types = sorted(df_fault['label'].unique())
        sel_faults  = st.multiselect(
            "Lọc theo loại lỗi", fault_types, default=fault_types, key='tab1_faults'
        )
    with col_filter2:
        date_range = st.date_input(
            "Lọc theo ngày",
            value=(df_fault['date'].min(), df_fault['date'].max()),
            key='tab1_date'
        )

    df_show = df_fault[df_fault['label'].isin(sel_faults)]
    if len(date_range) == 2:
        start, end = str(date_range[0]), str(date_range[1])
        df_show = df_show[(df_show['date'] >= start) & (df_show['date'] <= end)]

    st.write(f"Tổng: **{len(df_show):,}** dòng")
    st.dataframe(
        df_show[['date', 'string', 'nhom', 'mppt', 'label',
                 'tmax', 'ux_utb', 'di_max', 'du_max', 'delta_v']],
        use_container_width=True, height=400
    )

# ══════════════════════════════════════════════
# TAB 2 — THEO PV STRING
# ══════════════════════════════════════════════
with tab2:
    st.subheader("Chi tiết từng PV String")

    selected_pv = st.selectbox("Chọn PV String", sorted(df['string'].unique()))
    df_pv       = df[df['string'] == selected_pv].copy()
    pv_counts   = df_pv['label'].value_counts()
    pv_pct      = (pv_counts / pv_counts.sum() * 100).round(1)

    # Metric cards
    metric_cols = st.columns(min(len(pv_counts), 5))
    for i, (label, cnt) in enumerate(pv_counts.items()):
        metric_cols[i % 5].metric(
            f"{label}",
            f"{cnt}",
            f"{pv_pct[label]}%"
        )

    st.markdown("---")

    # Biểu đồ cột theo PV string
    fig2, ax2 = plt.subplots(figsize=(8, 4))
    colors2   = [COLOR_MAP.get(l, '#95a5a6') for l in pv_counts.index]
    bars2     = ax2.bar(pv_counts.index, pv_counts.values,
                        color=colors2, edgecolor='white', linewidth=0.8, width=0.5)

    for bar, p, v in zip(bars2, pv_pct.values, pv_counts.values):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(pv_counts.values) * 0.015,
            f'{p}%\n({v})',
            ha='center', va='bottom', fontsize=9, fontweight='bold', color='#333'
        )

    ax2.set_title(f"Phân loại lỗi – PV String {selected_pv}", fontsize=13)
    ax2.set_xlabel("Loại lỗi", fontsize=11)
    ax2.set_ylabel("Số lần", fontsize=11)
    ax2.spines[['top', 'right']].set_visible(False)
    ax2.set_ylim(0, max(pv_counts.values) * 1.18)

    # Chú thích bên ngoài
    legend2 = [
        mpatches.Patch(
            color=COLOR_MAP.get(l, '#95a5a6'),
            label=f"{l}  –  {LABEL_DESC.get(l, '')}  ({pv_pct[l]}%)"
        )
        for l in pv_counts.index
    ]
    ax2.legend(handles=legend2, bbox_to_anchor=(1.01, 1),
               loc='upper left', fontsize=9, framealpha=0.95, edgecolor='#ccc')

    plt.tight_layout()
    st.pyplot(fig2)

    st.markdown("---")

    # Bảng chi tiết
    st.subheader(f"📋 Danh sách ngày – PV String {selected_pv}")
    df_pv_show = df_pv.copy()
    df_pv_show['date'] = df_pv_show['date'].dt.strftime('%Y-%m-%d')
    df_pv_show = df_pv_show.sort_values('date').reset_index(drop=True)

    # Lọc loại lỗi
    pv_fault_types = sorted(df_pv_show['label'].unique())
    sel_pv_faults  = st.multiselect(
        "Lọc theo loại lỗi", pv_fault_types, default=pv_fault_types, key='tab2_faults'
    )
    df_pv_show = df_pv_show[df_pv_show['label'].isin(sel_pv_faults)]

    st.write(f"Tổng: **{len(df_pv_show):,}** ngày")
    st.dataframe(
        df_pv_show[['date', 'label', 'tmax', 'thr', 'ux_utb',
                    'di_max', 'du_max', 'delta_v']],
        use_container_width=True, height=400
    )

# ══════════════════════════════════════════════
# TAB 3 — THEO THỜI GIAN
# ══════════════════════════════════════════════
with tab3:
    st.subheader("Xu hướng lỗi theo thời gian")

    daily = df.groupby(['date', 'label']).size().unstack(fill_value=0)

    fig3, ax3 = plt.subplots(figsize=(13, 5))
    for col in daily.columns:
        ax3.plot(daily.index, daily[col],
                 label=f"{col} – {LABEL_DESC.get(col, '')}",
                 color=COLOR_MAP.get(col, '#95a5a6'),
                 linewidth=1.8)

    ax3.set_title("Số lần xuất hiện từng loại lỗi theo ngày", fontsize=13)
    ax3.set_xlabel("Ngày", fontsize=11)
    ax3.set_ylabel("Số lần", fontsize=11)
    ax3.spines[['top', 'right']].set_visible(False)
    ax3.legend(bbox_to_anchor=(1.01, 1), loc='upper left',
               fontsize=9, framealpha=0.95, edgecolor='#ccc')
    plt.tight_layout()
    st.pyplot(fig3)

    st.markdown("---")

    # Top 10 ngày nhiều lỗi nhất
    st.subheader("🔴 Top 10 ngày nhiều lỗi nhất")
    df_bad   = df[df['label'] != 'OK'].copy()
    top_days = (
        df_bad.groupby('date').size()
        .sort_values(ascending=False)
        .head(10)
        .reset_index()
    )
    top_days.columns = ['Ngày', 'Số lỗi']
    top_days['Ngày'] = top_days['Ngày'].dt.strftime('%Y-%m-%d')

    fig4, ax4 = plt.subplots(figsize=(9, 4))
    bars4 = ax4.barh(top_days['Ngày'][::-1], top_days['Số lỗi'][::-1],
                     color='#e74c3c', edgecolor='white', linewidth=0.8)
    for bar, val in zip(bars4, top_days['Số lỗi'][::-1]):
        ax4.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                 str(val), va='center', fontsize=10, fontweight='bold')
    ax4.set_title("Top 10 ngày có nhiều lỗi nhất", fontsize=13)
    ax4.set_xlabel("Số lỗi", fontsize=11)
    ax4.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig4)

    st.dataframe(top_days, use_container_width=True)

    st.markdown("---")

    # Bảng chi tiết ngày lỗi nhiều nhất
    st.subheader("📋 Chi tiết lỗi theo ngày cụ thể")
    selected_date = st.selectbox(
        "Chọn ngày",
        sorted(df_bad['date'].dt.strftime('%Y-%m-%d').unique(), reverse=True)
    )
    df_date = df[df['date'].dt.strftime('%Y-%m-%d') == selected_date].copy()
    df_date = df_date.sort_values('string').reset_index(drop=True)
    df_date['date'] = df_date['date'].dt.strftime('%Y-%m-%d')

    st.write(f"Ngày **{selected_date}** — Tổng **{len(df_date)}** PV string")
    st.dataframe(
        df_date[['string', 'nhom', 'mppt', 'label',
                 'tmax', 'ux_utb', 'di_max', 'du_max', 'delta_v']],
        use_container_width=True
    )
