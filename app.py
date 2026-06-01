"""
Aplikasi Analisis Pola Hubungan Antara Faktor Gaya Hidup dan Penyakit Hipertensi
Menggunakan Algoritma FP-Growth
"""

import os
import io
import math
from collections import Counter
import pandas as pd
import streamlit as st
from mlxtend.frequent_patterns import fpgrowth, association_rules

# ============================================================
# KONFIGURASI HALAMAN
# ============================================================
st.set_page_config(
    page_title="Analisis FP-Growth Hipertensi",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# CUSTOM CSS
# ============================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Poppins', sans-serif;
    }

    .stApp { background-color: #f5f7fa; }

    .main-header {
        font-size: 2.2rem;
        font-weight: 800;
        line-height: 1.2;
        margin-bottom: 0.25rem;
        letter-spacing: -0.5px;
        text-transform: uppercase;
        background: linear-gradient(45deg, #1a3a5c, #3498db);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .sub-header {
        color: #2e6da4;
        font-size: 1.1rem;
        font-weight: 600;
        margin-top: 1.5rem;
        margin-bottom: 0.5rem;
        border-bottom: 2px solid #dce8f5;
        padding-bottom: 0.35rem;
    }

    .info-box {
        background-color: #eef4fb;
        border-left: 5px solid #2e6da4;
        border-radius: 0 6px 6px 0;
        padding: 0.85rem 1.1rem;
        margin-bottom: 1.2rem;
        color: #1a3a5c;
        font-size: 0.9rem;
        line-height: 1.6;
    }

    .metric-card {
        background-color: #ffffff;
        border: 1px solid #d6e4f0;
        border-top: 4px solid #2e6da4;
        border-radius: 8px;
        padding: 1rem 1.2rem;
        text-align: center;
        box-shadow: 0 2px 6px rgba(46, 109, 164, 0.08);
    }
    .metric-card .metric-value { font-size: 2rem; font-weight: 700; color: #1a3a5c; }
    .metric-card .metric-label { font-size: 0.8rem; color: #5a7a96; text-transform: uppercase; margin-top: 0.2rem; }

    .warning-box {
        background-color: #fff8e1;
        border-left: 5px solid #f9a825;
        border-radius: 0 6px 6px 0;
        padding: 0.75rem 1rem;
        color: #5d4037;
        font-size: 0.88rem;
    }

    .highlight-box {
        background-color: #e8f5e9;
        border-left: 5px solid #2e7d32;
        border-radius: 0 6px 6px 0;
        padding: 0.85rem 1.1rem;
        margin-bottom: 1.2rem;
        color: #1b5e20;
        font-size: 0.9rem;
        line-height: 1.6;
    }

    .stTabs [data-baseweb="tab-list"] { gap: 2rem; }
    .stTabs [data-baseweb="tab"] { height: 3rem; font-weight: 600; font-size: 1rem; }
</style>
""", unsafe_allow_html=True)


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown("""
    <div style="
        background: linear-gradient(135deg, #2e6da4 0%, #1a3a5c 100%);
        color: #ffffff;
        padding: 1.2rem 1rem;
        border-radius: 8px;
        text-align: center;
        font-size: 0.78rem;
        font-weight: 600;
        line-height: 1.5;
        letter-spacing: 0.2px;
        margin-bottom: 0.5rem;
    ">
        SISTEM DATA MINING HIPERTENSI
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown('<p style="color:#a8c8e8;font-size:0.8rem;font-weight:600;text-transform:uppercase;letter-spacing:0.5px;">Parameter Algoritma</p>', unsafe_allow_html=True)

    min_support = st.number_input(
        "Minimum Support (0-1)",
        min_value=0.01,
        max_value=1.00,
        value=0.30,
        step=0.01,
    )

    min_confidence = st.number_input(
        "Minimum Confidence (0-1)",
        min_value=0.01,
        max_value=1.00,
        value=0.70,
        step=0.01,
    )
    
    min_lift = st.number_input(
        "Minimum Lift",
        min_value=0.01,
        max_value=10.00,
        value=1.00,
        step=0.10,
    )

    st.markdown("---")

    st.markdown("""
    <small style="color:#7a9bbf;font-size:0.72rem;display:block;text-align:center;line-height:1.5;">
        Skripsi: Kevin - Analisis Pola Hubungan Faktor Gaya Hidup dan Hipertensi
    </small>
    """, unsafe_allow_html=True)


# ============================================================
# MAIN CONTENT
# ============================================================

# --- Header Banner Custom ---
import base64
HEADER_BANNER = "header_banner.png"
if os.path.exists(HEADER_BANNER):
    with open(HEADER_BANNER, "rb") as image_file:
        encoded_string = base64.b64encode(image_file.read()).decode()
    st.markdown(f"""
    <div style="
        width: 100%;
        height: 180px;
        background-image: url('data:image/png;base64,{encoded_string}');
        background-size: cover;
        background-position: center 30%;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
    "></div>
    """, unsafe_allow_html=True)

st.markdown('<h1 class="main-header" style="margin-top: 1rem;">Analisis Pola Hubungan Antara Faktor Gaya Hidup dan Penyakit Hipertensi</h1>', unsafe_allow_html=True)
st.markdown('<p style="color:#5a7a96;font-size:0.95rem;margin-bottom:1rem;">Menggunakan Algoritma FP-Growth &nbsp;|&nbsp; Data Mining &amp; Association Rule Mining</p>', unsafe_allow_html=True)

st.markdown("""
<div class="info-box">
    Sistem ini menganalisis pola hubungan antara faktor-faktor gaya hidup dengan kejadian penyakit hipertensi menggunakan
    algoritma <strong>FP-Growth</strong>. Tab di bawah ini memecah langkah-langkah algoritma secara mendetail (mulai dari transformasi data hingga pembentukan rule).
</div>
""", unsafe_allow_html=True)


try:
    # --- BACA DATASET ---
    DATASET_FILE = "dataset_hipertensi.xlsx"
    if not os.path.exists(DATASET_FILE):
        DATASET_FILE = "dataset_hipertensi.csv"
        if not os.path.exists(DATASET_FILE):
            raise FileNotFoundError("File dataset tidak ditemukan.")
        df_raw = pd.read_csv(DATASET_FILE)
    else:
        df_raw = pd.read_excel(DATASET_FILE, engine="openpyxl")

    # df_raw = df_raw.drop(['No','Umur','Jenis_Kelamin','Kelompok_Umur'],axis=1)        
    hipertensi_count = (df_raw["Status_Hipertensi"] == "Hipertensi").sum() if "Status_Hipertensi" in df_raw.columns else 0
    prehipertensi_count = (df_raw["Status_Hipertensi"] == "Prehipertensi").sum() if "Status_Hipertensi" in df_raw.columns else 0

    # ============================================================
    # TAHAP 0: TRANSFORMASI DATA (KODE ITEM)
    # ============================================================
    cols_to_transform = [c for c in df_raw.columns if c.lower() not in ["no", "id", "pasien_id", "umur","kelompok_umur",'jenis_kelamin']]
    
    def get_prefix(col_name):
        words = col_name.split('_')
        if len(words) > 1:
            return ''.join([w[0].upper() for w in words])
        else:
            return col_name[0].upper()

    data_kategori = []
    map_val_to_code = {} 
    code_to_desc = {}

    for i, col in enumerate(cols_to_transform, 1):
        prefix = get_prefix(col)
        # Ambil nilai unik dan urutkan alfabetis
        unique_vals = sorted(df_raw[col].dropna().unique())
        
        for j, val in enumerate(unique_vals, 1):
            code = f"{prefix}{j}"
            map_val_to_code[(col, val)] = code
            code_to_desc[code] = f"{col.replace('_', ' ')} = {val}"
            
            # Format untuk tampilan Tabel Bab 4
            if j == 1:
                data_kategori.append({"No": i, "Nama Kolom / Variabel": col.replace("_", " "), "Item (Kategori)": str(val), "Kode Item": code})
            else:
                data_kategori.append({"No": "", "Nama Kolom / Variabel": "", "Item (Kategori)": str(val), "Kode Item": code})

    df_kategori = pd.DataFrame(data_kategori)
    hipertensi_code = map_val_to_code.get(("Status_Hipertensi", "Hipertensi"), "SH_HIP")

    # Transformasi ke format kode item (MENGGUNAKAN SELURUH DATASET SEPERTI DI NOTEBOOK)
    df_trans_hip = df_raw.copy()
    for col in cols_to_transform:
        df_trans_hip[col] = df_trans_hip[col].apply(lambda x: map_val_to_code.get((col, x), x))
    df_trans_hip = df_trans_hip[cols_to_transform]

    transactions = [[str(item) for item in row if pd.notna(item)] for row in df_trans_hip.values]
    total_trans = len(transactions)
    min_support_count = math.ceil(min_support * total_trans)

    # DataFrame khusus untuk visualisasi di web dan excel
    df_trans_show = pd.DataFrame({
        'No Transaksi (TID)': df_raw['No'] if 'No' in df_raw.columns else df_raw.index + 1,
        'Itemset (Daftar Kode)': [", ".join(t) for t in transactions]
    })

    # ============================================================
    # TAHAP 1 & 2: FREQUENT 1-ITEMSET & ORDERED TRANSACTIONS
    # ============================================================
    item_counts = Counter()
    for t in transactions:
        item_counts.update(t)

    # Filter & Sort
    freq_1_itemset = {item: count for item, count in item_counts.items() if count >= min_support_count}
    freq_1_itemset = dict(sorted(freq_1_itemset.items(), key=lambda x: x[1], reverse=True))
    df_freq_1 = pd.DataFrame({"Kode Item": list(freq_1_itemset.keys()), "Support Count": list(freq_1_itemset.values())})

    ordered_transactions = []
    for t in transactions:
        filtered_t = [item for item in t if item in freq_1_itemset]
        sorted_t = sorted(filtered_t, key=lambda x: freq_1_itemset[x], reverse=True)
        if sorted_t:
             ordered_transactions.append(sorted_t)

    df_ordered_trans = pd.DataFrame({
        "TID": range(1, len(ordered_transactions)+1), 
        "Ordered Items": [", ".join(t) for t in ordered_transactions]
    })

    # ============================================================
    # TAHAP 3 & 4: CONDITIONAL PATTERN BASE & CONDITIONAL FP-TREE
    # ============================================================
    items_bottom_up = list(reversed(list(freq_1_itemset.keys())))
    cond_pattern_base = {} 
    
    for item in items_bottom_up:
        cond_pattern_base[item] = Counter()
        for t in ordered_transactions:
            if item in t:
                idx = t.index(item)
                prefix = t[:idx]
                if prefix:
                    cond_pattern_base[item][tuple(prefix)] += 1

    data_cpb = []
    for item in items_bottom_up:
        cpb = cond_pattern_base[item]
        cpb_str = ", ".join([f"{{{','.join(k)}}}:{v}" for k, v in cpb.items()]) if cpb else "-"
        data_cpb.append({"Item": item, "Conditional Pattern Base": cpb_str})
    df_cpb = pd.DataFrame(data_cpb)

    cond_fp_tree = {} 
    data_cfpt = []
    for item in items_bottom_up:
        cpb = cond_pattern_base[item]
        item_counts_in_cpb = Counter()
        for prefix, count in cpb.items():
            for p_item in prefix:
                item_counts_in_cpb[p_item] += count
        
        freq_in_cpb = {k: v for k, v in item_counts_in_cpb.items() if v >= min_support_count}
        cond_fp_tree[item] = freq_in_cpb
        cfpt_str = ", ".join([f"{k}:{v}" for k, v in freq_in_cpb.items()]) if freq_in_cpb else "-"
        data_cfpt.append({"Item": item, "Conditional FP-Tree": cfpt_str})
    df_cfpt = pd.DataFrame(data_cfpt)

    # ============================================================
    # TAHAP 5 & 6: MLXTEND UNTUK FREQUENT PATTERNS & RULES
    # ============================================================
    df_encoded = pd.get_dummies(df_trans_hip, prefix="", prefix_sep="").astype(bool)
    
    try:
        # Gunakan min_support secara langsung karena min_support_count manual sudah diselaraskan dengan math.ceil
        exact_min_support = min_support
        frequent_itemsets = fpgrowth(df_encoded, min_support=exact_min_support, use_colnames=True)
        frequent_itemsets['support_count'] = (frequent_itemsets['support'] * len(df_encoded)).round().astype(int)
        frequent_itemsets['itemsets_str'] = frequent_itemsets['itemsets'].apply(lambda x: ", ".join(sorted(list(x))))
        
        # Toleransi 1e-5 ditambahkan untuk mengatasi isu presisi floating-point pada Python/mlxtend
        # di mana nilai eksak seperti 36/45 bisa dievaluasi sebagai 0.7999999999999999
        rules_raw = association_rules(frequent_itemsets, metric="confidence", min_threshold=min_confidence - 1e-5)
        
        if not rules_raw.empty:
            rules_raw = rules_raw[rules_raw["lift"] > min_lift].copy()
            rules_raw['antecedents_str'] = rules_raw['antecedents'].apply(lambda x: ", ".join(sorted(list(x))))
            rules_raw['consequents_str'] = rules_raw['consequents'].apply(lambda x: ", ".join(sorted(list(x))))
            
            # Simpan semua rule sebelum difilter untuk kebutuhan penjabaran
            all_rules = rules_raw.copy()
            for col in ["support", "confidence"]:
                all_rules[col] = all_rules[col].round(3)
            all_rules["lift"] = all_rules["lift"].round(4)
            all_rules = all_rules.sort_values(["lift", "confidence"], ascending=[False, False]).reset_index(drop=True)
            all_rules.index = all_rules.index + 1

            rules = rules_raw[rules_raw['consequents_str'] == hipertensi_code].copy()
            
            # Salin untuk tab Evaluasi Lanjut dengan metrik lengkap & presisi tinggi
            rules_advanced = rules.copy()
            for col in ["support", "confidence", "leverage", "zhangs_metric", "jaccard", "kulczynski"]:
                if col in rules_advanced.columns:
                    rules_advanced[col] = rules_advanced[col].round(4)
            if "conviction" in rules_advanced.columns:
                rules_advanced["conviction"] = rules_advanced["conviction"].apply(
                    lambda x: round(x, 4) if pd.notnull(x) and x != float('inf') else x
                )
            rules_advanced = rules_advanced.sort_values(["lift", "confidence"], ascending=[False, False]).reset_index(drop=True)
            rules_advanced.index = rules_advanced.index + 1
            
            # Selesaikan pemrosesan rules dasar
            for col in ["support", "confidence"]:
                rules[col] = rules[col].round(3)
            rules["lift"] = rules["lift"].round(4)
            rules = rules.sort_values(["lift", "confidence"], ascending=[False, False]).reset_index(drop=True)
            rules.index = rules.index + 1
        else:
            all_rules = pd.DataFrame()
            rules = pd.DataFrame()
            rules_advanced = pd.DataFrame()
    except Exception as e:
        frequent_itemsets = pd.DataFrame()
        all_rules = pd.DataFrame()
        rules = pd.DataFrame()
        rules_advanced = pd.DataFrame()


    # ============================================================
    # TABS UI
    # ============================================================
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["Transformasi Data", "FP-Tree Base", "Pattern Base & Tree", "Rules & Knowledge", "Evaluasi Lanjut", "Prediksi Atribut"])

    # --- TAB 1 ---
    with tab1:
        st.markdown('<p class="sub-header">Dataset Asli (Raw Data)</p>', unsafe_allow_html=True)
        st.dataframe(df_raw.head(10), use_container_width=True)
        st.caption(f"Menampilkan 10 baris pertama dari total dataset ({len(df_raw)} baris).")
        
        st.markdown('<p class="sub-header">Transformasi Data Menjadi Kode Item</p>', unsafe_allow_html=True)
        st.markdown("Transformasi data dilakukan dengan mengubah data teks ke dalam format kode item yang lebih ringkas agar mudah diolah dalam perhitungan algoritma FP-Growth.")
        
        col1, col2 = st.columns([1, 1])
        with col1:
            st.markdown("**Tabel 1. Kategori & Kode Item**")
            st.dataframe(df_kategori, use_container_width=True, hide_index=True)
        with col2:
            st.markdown(f"**Tabel 2. Data Transaksi Format Kode ({total_trans} baris)**")
            st.dataframe(df_trans_show.head(15), use_container_width=True, hide_index=True)
            st.caption("Menampilkan 15 baris pertama dari data yang sudah ditransformasi.")

        st.markdown('<p class="sub-header">Konversi ke Format Data Binomial (One-Hot Encoding)</p>', unsafe_allow_html=True)
        st.markdown(
            "Langkah selanjutnya adalah mengonversi sekumpulan kode item tersebut menjadi format data **Binomial**. "
            "Pada lingkungan Python, proses ini dieksekusi menggunakan teknik **One-Hot Encoding** (`pd.get_dummies`). "
            "Setiap kolom mewakili satu kode item: bernilai **True** jika item tersebut ada pada transaksi, atau **False** jika tidak ada. "
            "Format inilah yang menjadi input langsung bagi algoritma FP-Growth melalui pustaka `mlxtend`."
        )
        # Tambahkan kolom TID untuk kemudahan baca
        df_ohe_show = df_encoded.copy()
        df_ohe_show.insert(0, "TID", df_raw["No"].values if "No" in df_raw.columns else range(1, len(df_ohe_show) + 1))
        st.dataframe(df_ohe_show.head(15), use_container_width=True, hide_index=True)
        st.caption(
            f"Menampilkan 15 baris pertama. Total: {len(df_ohe_show)} transaksi x {len(df_encoded.columns)} kolom item. "
            "Nilai True = item hadir, False = item tidak hadir dalam transaksi tersebut."
        )

    # --- TAB 2 ---
    with tab2:
        st.markdown('<p class="sub-header">Langkah 1: Nilai Minimum Support & Confidence</p>', unsafe_allow_html=True)
        st.markdown(f"""
        - **Minimum Support**: {min_support} x {total_trans} transaksi = **{min_support_count} kejadian**
        - **Minimum Confidence**: {min_confidence * 100}%
        """)

        st.markdown('<p class="sub-header">Langkah 2: Generate Frequent 1-Itemset</p>', unsafe_allow_html=True)
        st.markdown("Menghitung kemunculan tiap item dan membuang yang di bawah nilai minimum support, kemudian diurutkan secara descending.")
        st.dataframe(df_freq_1, use_container_width=False, hide_index=True)

        st.markdown('<p class="sub-header">Langkah 3 & 4: Tabel Transaksi Terurut & FP-Tree</p>', unsafe_allow_html=True)
        st.markdown("Mengurutkan item pada setiap transaksi berdasarkan urutan frequent 1-itemset. FP-Tree dibentuk dari tabel ini.")
        st.dataframe(df_ordered_trans.head(15), use_container_width=True, hide_index=True)

        st.markdown("**Visualisasi Subset FP-Tree (10 transaksi pertama untuk preview)**")
        try:
            # pyrefly: ignore [missing-import]
            import graphviz
            dot = graphviz.Digraph()
            dot.attr(rankdir='TB', size='8,8')
            dot.node('root', 'Null', shape='circle', style='filled', fillcolor='#eef4fb')
            
            tree_vis = {'id': 'root', 'item': 'Null', 'count': 0, 'children': {}}
            node_idx = 0
            for t in ordered_transactions[:10]:
                curr = tree_vis
                for item in t:
                    if item not in curr['children']:
                        node_idx += 1
                        child_id = f"n{node_idx}"
                        curr['children'][item] = {'id': child_id, 'item': item, 'count': 0, 'children': {}}
                    curr = curr['children'][item]
                    curr['count'] += 1
            
            def traverse(node):
                for child_item, child_node in node['children'].items():
                    label = f"{child_node['item']}\\n({child_node['count']})"
                    dot.node(child_node['id'], label, shape='circle', style='filled', fillcolor='#dce8f5')
                    dot.edge(node['id'], child_node['id'])
                    traverse(child_node)
            
            traverse(tree_vis)
            st.graphviz_chart(dot)
            st.caption("Catatan: FP-Tree Node-Link di atas hanya me-render 10 transaksi pertama agar tree tidak terlalu besar dan tetap terbaca di website.")
        except ImportError:
            st.info("Visualisasi Tree (Node Link) membutuhkan library graphviz. Silakan jalankan `pip install graphviz` di terminal Anda untuk melihatnya.")

    # --- TAB 3 ---
    with tab3:
        st.markdown('<p class="sub-header">Langkah 5: Bentuk Conditional Pattern Base</p>', unsafe_allow_html=True)
        st.markdown("Mencari prefix path dari setiap item yang ada di frequent 1-itemset (dimulai dari item dengan support terendah).")
        st.dataframe(df_cpb, use_container_width=True, hide_index=True)

        st.markdown('<p class="sub-header">Langkah 6: Bentuk Conditional FP-Tree</p>', unsafe_allow_html=True)
        st.markdown(f"Menghitung frekuensi item pada conditional pattern base dan membuang yang di bawah min_support_count ({min_support_count}).")
        st.dataframe(df_cfpt, use_container_width=True, hide_index=True)

        st.markdown('<p class="sub-header">Langkah 7: Generate Frequent Patterns</p>', unsafe_allow_html=True)
        st.markdown("Mengkombinasikan item dengan conditional FP-tree untuk membentuk frequent pattern final.")
        if not frequent_itemsets.empty:
            df_fp_show = frequent_itemsets[['itemsets_str', 'support_count', 'support']].copy()
            df_fp_show.columns = ["Frequent Pattern", "Support Count", "Support Value"]
            st.dataframe(df_fp_show.sort_values("Support Count", ascending=False).head(20), use_container_width=True, hide_index=True)
            st.caption(f"Menampilkan top 20 dari total {len(frequent_itemsets)} pattern yang ditemukan.")
        else:
            st.warning("Tidak ada frequent pattern yang ditemukan.")

    # --- TAB 4 ---
    with tab4:
        st.markdown('<p class="sub-header">Langkah 8: Strong Association Rules (Tahapan Penjabaran Lengkap)</p>', unsafe_allow_html=True)
        
        st.markdown("<b>1. Inisialisasi Parameter Minimum Confidence</b>", unsafe_allow_html=True)
        st.markdown(f"Penetapan nilai batas kepastian minimum sebesar **{int(min_confidence * 100)} persen** sebagai syarat mutlak pengujian. Himpunan *frequent pattern* dari tahap sebelumnya yang gagal menghasilkan probabilitas bersyarat di atas persentase ini akan langsung digugurkan oleh sistem.")
        
        st.markdown("<br><b>2. Ekstraksi Aturan Implikasi Logis If-Then</b>", unsafe_allow_html=True)
        jml_fp = len(frequent_itemsets) if not frequent_itemsets.empty else 0
        st.markdown(f"Proses pemecahan {jml_fp} himpunan *frequent pattern* menjadi dua elemen komputasi yang saling berimplikasi, yakni bagian premis *antecedent* di sisi kiri kondisi If dan bagian akibat *consequent* di sisi kanan kondisi Then.")
        
        if not all_rules.empty:
            df_all_rules_show = all_rules[['antecedents_str', 'consequents_str', 'support', 'confidence', 'lift']].copy()
            df_all_rules_show.columns = ["If (Antecedent)", "Then (Consequent)", "Support", "Confidence", "Lift"]
            st.dataframe(df_all_rules_show, use_container_width=True)
            st.caption(f"Tabel di atas memuat total {len(all_rules)} aturan implikasi dari seluruh kelas sebelum proses penyaringan khusus.")
        else:
            st.warning("Tidak ada rule awal yang terbentuk dari frequent pattern.")

        st.markdown("<br><b>3. Penyaringan Target Kesimpulan Spesifik</b>", unsafe_allow_html=True)
        st.markdown(f"Fungsi penyaringan spesifik pada sistem. Mengingat tujuan utama analisis ini adalah mencari pemicu penyakit, maka algoritma diperintahkan untuk hanya mengekstrak aturan yang bermuara secara mutlak pada status Hipertensi bersimbol kode **{hipertensi_code}** di bagian consequent.")
        
        st.markdown("<br><b>4. Penyajian Strong Association Rules</b>", unsafe_allow_html=True)
        st.markdown(f"Tabel hasil akhir komputasi di bawah ini memuat daftar aturan terkuat yang sukses melewati penyaringan Confidence {int(min_confidence * 100)} persen dan penyaringan target **{hipertensi_code}**.")
        if not rules.empty:
            df_rules_show = rules[['antecedents_str', 'consequents_str', 'support', 'confidence', 'lift']].copy()
            df_rules_show.columns = ["If (Antecedent)", "Then (Consequent)", "Support", "Confidence", "Lift"]
            st.dataframe(df_rules_show, use_container_width=True)
        else:
            st.warning("Tidak ada rule yang memenuhi parameter penyaringan akhir (target hipertensi).")

        st.markdown('<p class="sub-header">Langkah 9: Representasi Pengetahuan</p>', unsafe_allow_html=True)
        if not rules.empty:
            top_rule = rules.iloc[0]
            # Dekode kode ke deskripsi
            ant_codes = top_rule['antecedents_str'].split(", ")
            ant_desc = " DAN ".join([code_to_desc.get(c, c) for c in ant_codes])
            con_desc = code_to_desc.get(top_rule['consequents_str'], top_rule['consequents_str'])
            
            st.markdown(f"""
            <div class="info-box">
                Berdasarkan proses penggalian aturan, ditemukan pengetahuan baru (knowledge) yang paling kuat, yaitu:<br><br>
                <strong>JIKA</strong> pasien memiliki <em>{ant_desc}</em><br>
                <strong>MAKA</strong> kemungkinan besar pasien masuk kategori <em>{con_desc}</em>.<br><br>
                Tingkat Kepastian (Confidence): <strong>{top_rule['confidence']}</strong><br>
                Kekuatan Korelasi (Lift): <strong>{top_rule['lift']}</strong>
            </div>
             """, unsafe_allow_html=True)

    # --- TAB 5: Evaluasi Lanjut ---
    with tab5:
        st.markdown('<p class="sub-header">Evaluasi Kualitas Aturan Tingkat Lanjut (Advanced Evaluation)</p>', unsafe_allow_html=True)
        st.markdown("""
        Evaluasi tingkat lanjut membantu memvalidasi bahwa aturan asosiasi yang ditemukan bukan merupakan kebetulan belaka secara statistik, melainkan memiliki signifikansi asosiatif yang tinggi. Metrik-metrik ini dihitung secara otomatis menggunakan pustaka `mlxtend` standar industri.
        """)

        if not rules_advanced.empty:
            df_advanced_show = rules_advanced[['antecedents_str', 'consequents_str', 'support', 'confidence', 'lift', 'leverage', 'conviction', 'zhangs_metric', 'jaccard', 'kulczynski']].copy()
            df_advanced_show.columns = ["If (Antecedent)", "Then (Consequent)", "Support", "Confidence", "Lift", "Leverage", "Conviction", "Zhang's Metric", "Jaccard", "Kulczynski"]
            st.dataframe(df_advanced_show, use_container_width=True)
            st.caption(f"Menampilkan seluruh {len(rules_advanced)} aturan dengan metrik evaluasi lengkap.")
            
            # Kartu Edukasi Metrik
            st.markdown("### Glosarium & Cara Membaca Metrik Evaluasi")
            
            col_m1, col_m2 = st.columns(2)
            with col_m1:
                st.markdown("""
                <div style="background-color: #f8faff; padding: 15px; border-radius: 8px; border-left: 4px solid #1f77b4; margin-bottom: 10px;">
                    <h5 style="color: #1f77b4; margin-top: 0px; font-weight: 600;">1. Leverage (Daya Ungkit)</h5>
                    <p style="font-size: 13px; line-height: 1.4; margin-bottom: 0px;">Mengukur selisih antara frekuensi kemunculan anteseden dan konsekuen bersamaan, dengan frekuensi yang diharapkan jika keduanya independen secara statistik.<br>
                    <strong>Nilai 0:</strong> Independen sempurna.<br>
                    <strong>Nilai &gt; 0:</strong> Hubungan positif (sangat baik untuk skripsi, menandakan pengaruh nyata).</p>
                </div>
                <div style="background-color: #f8faff; padding: 15px; border-radius: 8px; border-left: 4px solid #1f77b4; margin-bottom: 10px;">
                    <h5 style="color: #1f77b4; margin-top: 0px; font-weight: 600;">2. Conviction (Keyakinan Implikasi)</h5>
                    <p style="font-size: 13px; line-height: 1.4; margin-bottom: 0px;">Mengukur seberapa kuat implikasi aturan didasarkan pada tingkat kesalahan (confidence 100% berarti zero-error).<br>
                    <strong>Nilai inf (Infinity):</strong> Implikasi mutlak.<br>
                    <strong>Nilai 1:</strong> Anteseden dan konsekuen tidak berhubungan.</p>
                </div>
                <div style="background-color: #f8faff; padding: 15px; border-radius: 8px; border-left: 4px solid #1f77b4; margin-bottom: 10px;">
                    <h5 style="color: #1f77b4; margin-top: 0px; font-weight: 600;">3. Zhang's Metric</h5>
                    <p style="font-size: 13px; line-height: 1.4; margin-bottom: 0px;">Metrik canggih yang mengevaluasi korelasi positif dan negatif sekaligus.<br>
                    <strong>Rentang nilai:</strong> [-1, 1].<br>
                    <strong>Dekat 1:</strong> Asosiasi positif sangat kuat.<br>
                    <strong>Dekat -1:</strong> Asosiasi negatif sangat kuat.</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col_m2:
                st.markdown("""
                <div style="background-color: #f8faff; padding: 15px; border-radius: 8px; border-left: 4px solid #2ca02c; margin-bottom: 10px;">
                    <h5 style="color: #2ca02c; margin-top: 0px; font-weight: 600;">4. Jaccard Similarity</h5>
                    <p style="font-size: 13px; line-height: 1.4; margin-bottom: 0px;">Mengukur tingkat kesamaan (overlap) atau tumpang tindih antara anteseden dan konsekuen.<br>
                    <strong>Rentang nilai:</strong> [0, 1].<br>
                    <strong>Makin dekat 1:</strong> Anteseden dan konsekuen sering muncul bersama-sama secara konsisten.</p>
                </div>
                <div style="background-color: #f8faff; padding: 15px; border-radius: 8px; border-left: 4px solid #2ca02c; margin-bottom: 10px;">
                    <h5 style="color: #2ca02c; margin-top: 0px; font-weight: 600;">5. Kulczynski Measure</h5>
                    <p style="font-size: 13px; line-height: 1.4; margin-bottom: 0px;">Mengukur rata-rata kepercayaan satu-arah dari anteseden ke konsekuen dan sebaliknya.<br>
                    <strong>Rentang nilai:</strong> [0, 1].<br>
                    <strong>Nilai &gt; 0.5:</strong> Menunjukkan hubungan asosiatif yang solid, tangguh terhadap data yang tidak seimbang (*unbalanced*).</p>
                </div>
                <div style="background-color: #f8faff; padding: 15px; border-radius: 8px; border-left: 4px solid #2ca02c; margin-bottom: 10px;">
                    <h5 style="color: #2ca02c; margin-top: 0px; font-weight: 600;">6. Lift Ratio</h5>
                    <p style="font-size: 13px; line-height: 1.4; margin-bottom: 0px;">Menunjukkan seberapa besar kemunculan anteseden meningkatkan peluang kemunculan konsekuen.<br>
                    <strong>Nilai &gt; 1:</strong> Korelasi positif (semakin tinggi nilainya, semakin besar kekuatan asosiasinya).</p>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.warning("Tidak ada aturan asosiasi yang ditemukan untuk dievaluasi.")

    # --- TAB 6: Prediksi Atribut ---
    with tab6:
        st.markdown('<p class="sub-header">Prediksi Risiko Hipertensi Berdasarkan Atribut Pasien</p>', unsafe_allow_html=True)
        st.markdown('<div class="info-box">Pilih nilai atribut pasien di bawah ini. Sistem akan <strong>mencocokkan rule asosiasi</strong> yang telah ditemukan dan menampilkan prediksi risiko hipertensi berdasarkan pola yang ada dalam dataset.</div>', unsafe_allow_html=True)

        if rules.empty:
            st.warning("Belum ada rule yang ditemukan. Silakan sesuaikan parameter minimum support / confidence di sidebar.")
        else:
            predictor_cols = [c for c in cols_to_transform if c.lower() not in ["status_hipertensi"]]

            st.markdown('<p class="sub-header">Masukkan Data Pasien</p>', unsafe_allow_html=True)
            st.markdown("Pilih nilai untuk setiap atribut pasien. Biarkan tanda ( - ) jika atribut tidak diketahui.")

            selected_codes = []
            selected_attrs = {}

            with st.form(key="prediksi_form"):
                n = len(predictor_cols)
                form_left, form_right = st.columns(2)
                for i, col_name in enumerate(predictor_cols):
                    unique_vals = sorted(df_raw[col_name].dropna().unique())
                    target_col = form_left if i < (n + 1) // 2 else form_right
                    chosen_val = target_col.selectbox(
                        label=col_name.replace("_", " "),
                        options=["-"] + [str(v) for v in unique_vals],
                        key=f"pred_{col_name}"
                    )
                    if chosen_val != "-":
                        code = map_val_to_code.get((col_name, chosen_val), None)
                        if code:
                            selected_codes.append(code)
                            selected_attrs[col_name] = chosen_val
                submitted = st.form_submit_button("Cari Rule yang Cocok", use_container_width=True)

            if submitted:
                if not selected_codes:
                    st.warning("Silakan pilih minimal satu atribut pasien terlebih dahulu.")
                else:
                    input_set = set(selected_codes)
                    matched_rules = [r for _, r in rules.iterrows() if set(r['antecedents']).issubset(input_set)]

                    st.markdown("---")
                    st.markdown('<p class="sub-header">Atribut yang Dipilih</p>', unsafe_allow_html=True)

                    # Chip atribut - inline style per chip, tidak multiline
                    cs = "display:inline-block;background:linear-gradient(135deg,#2e6da4,#1a3a5c);color:white;padding:5px 14px;border-radius:20px;font-size:0.82rem;font-weight:500;margin:4px;"
                    chips = "".join(
                        f'<span style="{cs}">{k.replace("_", " ")}: {v} <small style="opacity:0.75;">({map_val_to_code.get((k, v), "")})</small></span>'
                        for k, v in selected_attrs.items()
                    )
                    st.markdown(f'<div style="margin-bottom:1.2rem;line-height:2.6;">{chips}</div>', unsafe_allow_html=True)

                    st.markdown('<p class="sub-header">Hasil Pencocokan Rule</p>', unsafe_allow_html=True)

                    if not matched_rules:
                        st.markdown('<div class="warning-box"><strong>Tidak ada rule yang cocok</strong> dengan kombinasi atribut yang dipilih. Coba tambahkan lebih banyak atribut atau turunkan nilai minimum support / confidence di sidebar.</div>', unsafe_allow_html=True)
                    else:
                        matched_rules.sort(key=lambda r: (r['confidence'], r['lift']), reverse=True)
                        best = matched_rules[0]
                        best_conf = best['confidence']
                        best_lift = best['lift']

                        # Level risiko (tanpa emoji)
                        if best_conf >= 0.9:
                            risk_label = "RISIKO TINGGI"
                            risk_color = "#c0392b"
                            risk_bg = "#fdecea"
                            risk_border = "#e74c3c"
                            risk_desc = "Berdasarkan kombinasi atribut ini, risiko hipertensi sangat tinggi."
                        elif best_conf >= 0.75:
                            risk_label = "RISIKO SEDANG-TINGGI"
                            risk_color = "#b9470e"
                            risk_bg = "#fef5e7"
                            risk_border = "#e67e22"
                            risk_desc = "Kombinasi atribut ini menunjukkan kecenderungan hipertensi yang signifikan."
                        elif best_conf >= 0.50:
                            risk_label = "RISIKO SEDANG"
                            risk_color = "#9a7d0a"
                            risk_bg = "#fffbeb"
                            risk_border = "#f1c40f"
                            risk_desc = "Terdapat indikasi risiko hipertensi berdasarkan pola yang ditemukan."
                        else:
                            risk_label = "RISIKO RENDAH"
                            risk_color = "#1e8449"
                            risk_bg = "#eafaf1"
                            risk_border = "#27ae60"
                            risk_desc = "Kombinasi atribut ini memiliki risiko hipertensi yang relatif rendah."

                        # Kartu risiko - dibangun sebagai string tunggal tanpa multiline f-string
                        n_rules = len(matched_rules)
                        card = (
                            '<div style="background:' + risk_bg + ';border:2px solid ' + risk_border + ';border-radius:12px;padding:1.5rem 2rem;margin-bottom:1.5rem;text-align:center;">'
                            '<div style="font-size:0.75rem;font-weight:700;letter-spacing:2px;text-transform:uppercase;color:' + risk_color + ';margin-bottom:0.3rem;">Hasil Prediksi</div>'
                            '<div style="font-size:1.8rem;font-weight:800;color:' + risk_color + ';margin-bottom:0.4rem;">' + risk_label + '</div>'
                            '<div style="font-size:0.9rem;color:#555;margin-bottom:1.2rem;">' + risk_desc + '</div>'
                            '<div style="display:flex;justify-content:center;gap:3rem;">'
                            '<div><div style="font-size:1.5rem;font-weight:700;color:' + risk_color + ';">' + f"{best_conf:.1%}" + '</div><div style="font-size:0.72rem;color:#888;text-transform:uppercase;letter-spacing:1px;">Confidence</div></div>'
                            '<div><div style="font-size:1.5rem;font-weight:700;color:' + risk_color + ';">' + f"{best_lift:.3f}" + '</div><div style="font-size:0.72rem;color:#888;text-transform:uppercase;letter-spacing:1px;">Lift</div></div>'
                            '<div><div style="font-size:1.5rem;font-weight:700;color:' + risk_color + ';">' + str(n_rules) + '</div><div style="font-size:0.72rem;color:#888;text-transform:uppercase;letter-spacing:1px;">Rule Cocok</div></div>'
                            '</div></div>'
                        )
                        st.markdown(card, unsafe_allow_html=True)

                        # Tabel rule yang cocok
                        st.markdown(f"**Detail {n_rules} Rule yang Cocok:**")
                        rows = []
                        for rank, rule in enumerate(matched_rules, 1):
                            ant_codes_list = sorted(list(rule['antecedents']))
                            ant_desc_str = " + ".join([code_to_desc.get(c, c) for c in ant_codes_list])
                            rows.append({
                                "No": rank,
                                "If (Antecedent)": rule['antecedents_str'],
                                "Then (Consequent)": rule['consequents_str'],
                                "Deskripsi Antecedent": ant_desc_str,
                                "Support": f"{rule['support']:.3f}",
                                "Confidence": f"{rule['confidence']:.3f}",
                                "Lift": f"{rule['lift']:.4f}",
                            })
                        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

                        # Interpretasi rule terkuat
                        st.markdown('<p class="sub-header">Interpretasi Rule Terkuat</p>', unsafe_allow_html=True)
                        best_ant_desc = " DAN ".join([code_to_desc.get(c, c) for c in sorted(list(best['antecedents']))])
                        best_con_desc = code_to_desc.get(best['consequents_str'], best['consequents_str'])
                        interp = (
                            '<div class="highlight-box">'
                            '<strong>Rule Terkuat yang Ditemukan:</strong><br><br>'
                            '<strong>JIKA</strong> pasien memiliki kondisi: <em>' + best_ant_desc + '</em><br>'
                            '<strong>MAKA</strong> kemungkinan besar pasien masuk kategori: <em>' + best_con_desc + '</em><br><br>'
                            '<strong>Confidence:</strong> ' + f"{best_conf:.1%}" + ' &nbsp;|&nbsp; '
                            '<strong>Lift:</strong> ' + f"{best_lift:.4f}" + ' &nbsp;|&nbsp; '
                            '<strong>Support:</strong> ' + f"{best['support']:.3f}"
                            '</div>'
                        )
                        st.markdown(interp, unsafe_allow_html=True)

    # ============================================================
    # TOMBOL DOWNLOAD EXCEL
    # ============================================================
    st.markdown("---")
    st.markdown("### Ekspor Laporan Lengkap")
    st.markdown("Anda dapat mengunduh seluruh tabel perhitungan di atas ke dalam file Excel untuk disalin ke dokumen Skripsi ().")
    
    # Generate Excel in memory
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
        df_kategori.to_excel(writer, sheet_name='1. Transformasi Data', index=False)
        df_trans_show.to_excel(writer, sheet_name='2. Data Transaksi', index=False)
        df_freq_1.to_excel(writer, sheet_name='3. Freq 1-Itemset', index=False)
        df_ordered_trans.to_excel(writer, sheet_name='4. Transaksi Terurut', index=False)
        df_cpb.to_excel(writer, sheet_name='5. Cond Pattern Base', index=False)
        df_cfpt.to_excel(writer, sheet_name='6. Cond FP-Tree', index=False)
        if not frequent_itemsets.empty:
            df_fp_export = frequent_itemsets[['itemsets_str', 'support_count', 'support']].copy()
            df_fp_export.columns = ["Frequent Pattern", "Support Count", "Support"]
            df_fp_export.to_excel(writer, sheet_name='7. Frequent Patterns', index=False)
        if not rules.empty:
            df_rules_export = rules[['antecedents_str', 'consequents_str', 'support', 'confidence', 'lift']].copy()
            df_rules_export.columns = ["Antecedents", "Consequents", "Support", "Confidence", "Lift"]
            df_rules_export.to_excel(writer, sheet_name='8. Association Rules', index=False)
        if not rules_advanced.empty:
            df_rules_adv_export = rules_advanced[['antecedents_str', 'consequents_str', 'support', 'confidence', 'lift', 'leverage', 'conviction', 'zhangs_metric', 'jaccard', 'kulczynski']].copy()
            df_rules_adv_export.columns = ["Antecedents", "Consequents", "Support", "Confidence", "Lift", "Leverage", "Conviction", "Zhang's Metric", "Jaccard", "Kulczynski"]
            df_rules_adv_export.to_excel(writer, sheet_name='9. Advanced Evaluation', index=False)

    excel_data = output.getvalue()
    st.download_button(
        label="Download Semua Tabel (Excel)",
        data=excel_data,
        file_name="langkah_algoritma_fpgrowth_bab4.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )

except FileNotFoundError as e:
    st.error(f"Dataset Tidak Ditemukan: {e}")
except Exception as e:
    st.error(f"Terjadi Kesalahan: {e}")
