import streamlit as st
import pandas as pd
from mlxtend.frequent_patterns import fpgrowth, association_rules
from mlxtend.preprocessing import TransactionEncoder

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="Analisis Pola Gaya Hidup & Hipertensi",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================
# KONSTANTA - ATRIBUT
# =========================
KOLOM_BUANG = [
    'No',
    'Transaksi_ARM',
    'Umur',
    'Sistolik',
    'Diastolik',
    'Klasifikasi_Tekanan_Darah',
    'Kelompok_Umur',
    'Jenis_Kelamin'
]

ATRIBUT_GAYA_HIDUP = [
    'Pola_Makan',
    'Aktivitas_Fisik',
    'Merokok',
    'Stres',
    'Pola_Tidur',
    'Obesitas',
]

TARGET = 'Status_Hipertensi'

def get_prefix(col_name):
    words = col_name.split('_')
    if len(words) > 1:
        return ''.join([w[0].upper() for w in words])
    else:
        return col_name[0].upper()

def get_value_mapping(col_name):
    """
    Mengambil semua nilai unik dari kolom di df_raw secara konsisten
    dan mengurutkannya agar pemetaan angka (1, 2, 3...) tidak berubah-ubah.
    """
    if col_name in df_raw.columns:
        # Urutkan nilai unik agar indeksnya konsisten (misal: alfabetis)
        unique_vals = sorted(df_raw[col_name].dropna().unique())
        return {val: i+1 for i, val in enumerate(unique_vals)}
    return {}

def encode_item(col_name, value):
    """Buat item transaksi baru: PREFIX+Angka (Contoh: PM1, AF2, SH1)"""
    prefix = get_prefix(col_name)
    mapping = get_value_mapping(col_name)
    idx = mapping.get(value, 1) # Fallback ke 1 jika tidak ditemukan
    return f"{prefix}{idx}"

def decode_item(item):
    """
    Ubah item kode (misal 'PM1') kembali menjadi
    kalimat natural (misal 'pola makan: tinggi garam').
    """
    # Cari atribut yang cocok berdasarkan huruf depan (Prefix)
    matched_col = None
    for col in ATRIBUT_GAYA_HIDUP + [TARGET]:
        if item.startswith(get_prefix(col)):
            matched_col = col
            break
            
    if not matched_col:
        return item
        
    prefix = get_prefix(matched_col)
    # Ambil angka indeks di belakang prefix
    try:
        idx = int(item.replace(prefix, ""))
    except ValueError:
        return item
        
    # Ambil teks asli berdasarkan angka indeks tersebut
    mapping = get_value_mapping(matched_col)
    inverse_mapping = {v: k for k, v in mapping.items()}
    value_original = inverse_mapping.get(idx, "tidak diketahui")
    
    col_label = matched_col.replace('_', ' ').lower()
    value_clean = str(value_original).replace('_', ' ').lower()
    
    return f"{col_label}: {value_clean}"
# =========================
# LOAD DATA
# =========================
@st.cache_data
def load_data(path='dataset_hipertensi.xlsx', sheet='Dataset'):
    return pd.read_excel(path, sheet_name=sheet, header=0)

df_raw = load_data()

# =========================
# HEADER
# =========================
st.title("Analisis Pola Gaya Hidup & Hipertensi")
st.caption("Menggunakan Algoritma FP-Growth untuk Menemukan Pola Asosiasi")
st.divider()

# =========================
# SIDEBAR
# =========================
with st.sidebar:

    try:
        st.image("contoh1.jpg", use_container_width=True)
    except:
        pass

    st.markdown("### Tentang Aplikasi")
    st.info(
        "Aplikasi ini menerapkan algoritma FP-Growth "
        "untuk menemukan pola hubungan antara faktor "
        "gaya hidup dan risiko hipertensi berdasarkan "
        "data rekam medis pasien."
    )

    st.markdown("---")
    st.markdown("### Parameter FP-Growth")

    min_support = st.slider(
        "Minimum Support",
        min_value=0.01, max_value=1.0,
        value=0.3, step=0.01
    )

    min_confidence = st.slider(
        "Minimum Confidence",
        min_value=0.01, max_value=1.0,
        value=0.7, step=0.01
    )

    min_lift = st.slider(
        "Minimum Lift",
        min_value=0.0, max_value=5.0,
        value=1.0, step=0.1
    )

    # st.markdown("---")
    # st.markdown("### Atribut Gaya Hidup")



# =========================
# TAB NAVIGASI
# =========================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Dataset",
    "Preprocessing",
    "FP-Growth & Rules",
    "Analisis Hipertensi",
    "Prediksi Data Baru"
])

# ============================================================
# TAB 1 - DATASET
# ============================================================
with tab1:

    st.subheader("Dataset Mentah Hipertensi")
    st.dataframe(df_raw, use_container_width=True, height=400)

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Baris", len(df_raw))
    col2.metric("Total Kolom", len(df_raw.columns))
    col3.metric("Missing Value", df_raw.isnull().sum().sum())

    st.markdown("#### Distribusi Status Hipertensi")

    if TARGET in df_raw.columns:
        dist = df_raw[TARGET].value_counts().reset_index()
        dist.columns = ['Status', 'Jumlah']
        dist['Persentase (%)'] = (
            dist['Jumlah'] / dist['Jumlah'].sum() * 100
        ).round(2)
        st.dataframe(dist, use_container_width=True, hide_index=True)
    st.divider()
    st.markdown("### Atribut Yang di gunakan")
    for attr in ATRIBUT_GAYA_HIDUP:
        prefix = get_prefix(attr)
        st.markdown(f"- `{attr}`")

    st.markdown(f"**Target:** `{TARGET}`")
# ============================================================
# TAB 2 - PREPROCESSING
# ============================================================
with tab2:

    st.subheader("Preprocessing & Seleksi Fitur")

    # =========================
    # STEP 1 - Hapus missing value
    # =========================
    st.markdown("#### Langkah 1 — Hapus Missing Value")

    df_clean = df_raw.dropna()

    col1, col2 = st.columns(2)
    col1.metric("Baris Sebelum", len(df_raw))
    col2.metric("Baris Sesudah", len(df_clean))

    # =========================
    # STEP 2 - Seleksi atribut
    # =========================
    st.markdown("#### Langkah 2 — Seleksi Atribut Gaya Hidup + Target")

    kolom_tersedia = [k for k in ATRIBUT_GAYA_HIDUP if k in df_clean.columns]
    if TARGET in df_clean.columns:
        kolom_tersedia.append(TARGET)

    df_selected = df_clean[kolom_tersedia].copy()

    st.success(
        f"Kolom dipilih: {', '.join(kolom_tersedia)}"
    )

    with st.expander("Lihat Tabel Setelah Seleksi"):
        st.dataframe(df_selected, use_container_width=True, height=350)

    # =========================
    # STEP 3 - Distribusi atribut
    # =========================
    st.markdown("#### Langkah 3 — Distribusi Atribut")

    cols = st.columns(3)
    for idx, attr in enumerate(ATRIBUT_GAYA_HIDUP):
        if attr in df_selected.columns:
            dist = df_selected[attr].value_counts().reset_index()
            dist.columns = [attr, 'Jumlah']
            with cols[idx % 3]:
                st.markdown(f"**{attr}**")
                st.dataframe(dist, use_container_width=True, hide_index=True)

    # =========================
    # STEP 4 - Transformasi transaksi (dinamis)
    # =========================
    st.markdown("#### Langkah 4 — Transformasi Transaksi")

    st.caption(
        "Setiap kolom dikodekan secara dinamis menggunakan **prefix** "
        "dari singkatan nama kolom. Format item: `PREFIX=Nilai`."
    )

    # Tampilkan tabel pemetaan prefix
    prefix_map = {
        col: get_prefix(col)
        for col in kolom_tersedia
    }
    df_prefix = pd.DataFrame(
        list(prefix_map.items()),
        columns=['Nama Kolom', 'Prefix']
    )
    with st.expander("Lihat Pemetaan Prefix Kolom"):
        st.dataframe(df_prefix, use_container_width=True, hide_index=True)

    # Bangun transaksi menggunakan prefix dinamis
    transactions = []
    for _, row in df_selected.iterrows():
        transaksi = [
            encode_item(col, row[col])
            for col in df_selected.columns
        ]
        transactions.append(transaksi)

    with st.expander("Contoh Transaksi (10 Pertama)"):
        for i, t in enumerate(transactions[:10]):
            st.markdown(f"`T{i+1}:` {' | '.join(t)}")

    # =========================
    # STEP 5 - One-Hot Encoding
    # =========================
    st.markdown("#### Langkah 5 — One Hot Encoding")

    te = TransactionEncoder()
    te_ary = te.fit(transactions).transform(transactions)
    df_transaksi = pd.DataFrame(te_ary, columns=te.columns_)

    with st.expander("Lihat Binary Matrix"):
        st.dataframe(df_transaksi.head(), use_container_width=True)
        st.caption(
            f"Dimensi: {df_transaksi.shape[0]} baris "
            f"x {df_transaksi.shape[1]} kolom"
        )

# ============================================================
# TAB 3 - FP-GROWTH & RULES
# ============================================================
with tab3:

    st.subheader("Frequent Itemset & Association Rules")

    frequent_itemsets = fpgrowth(
        df_transaksi,
        min_support=max(0.001, min_support - 1e-5),
        use_colnames=True
    )

    frequent_itemsets['length'] = frequent_itemsets['itemsets'].apply(len)

    frequent_itemsets_display = frequent_itemsets.copy()
    frequent_itemsets_display['itemsets'] = (
        frequent_itemsets_display['itemsets']
        .apply(lambda x: ', '.join(list(x)))
    )
    frequent_itemsets_display['support'] = (
        frequent_itemsets_display['support'].round(4)
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Frequent Itemset", len(frequent_itemsets))
    col2.metric("Min Support",    f"{min_support:.2f}")
    col3.metric("Min Confidence", f"{min_confidence:.2f}")

    st.markdown("#### Frequent Itemset")

    for length in sorted(frequent_itemsets['length'].unique()):
        subset = frequent_itemsets_display[
            frequent_itemsets_display['length'] == length
        ]
        with st.expander(f"Itemset Panjang {length} — {len(subset)} itemset"):
            st.dataframe(
                subset[['itemsets', 'support', 'length']].reset_index(drop=True),
                use_container_width=True
            )

    # =========================
    # ASSOCIATION RULE
    # =========================
    st.markdown("#### Association Rules")

    if len(frequent_itemsets) > 0:

        # Menggunakan min_confidence - 1e-5 untuk mengatasi masalah presisi floating point
        rules = association_rules(
            frequent_itemsets,
            metric="confidence",
            min_threshold=min_confidence - 1e-5
        )
        
        # Filter berdasarkan minimum lift
        # Menggunakan min_lift - 1e-5 untuk mengatasi presisi floating point
        rules = rules[rules['lift'] > (min_lift - 1e-5)]
        
        rules = rules.sort_values(by='lift', ascending=False).reset_index(drop=True)

        rules['antecedents'] = rules['antecedents'].apply(
            lambda x: ', '.join(list(x))
        )
        rules['consequents'] = rules['consequents'].apply(
            lambda x: ', '.join(list(x))
        )

        st.success(f"Total Rule Ditemukan: {len(rules)}")

        rules_display = rules[[
            'antecedents', 'consequents',
            'support', 'confidence', 'lift'
        ]].copy()
        rules_display['support']    = rules_display['support'].round(4)
        rules_display['confidence'] = rules_display['confidence'].round(4)
        rules_display['lift']       = rules_display['lift'].round(4)

        with st.expander("Lihat Semua Rules"):
            st.dataframe(rules_display, use_container_width=True, height=400)

    else:
        st.error("Frequent itemset tidak ditemukan. Turunkan minimum support.")
        rules = pd.DataFrame()

# ============================================================
# TAB 4 - ANALISIS HIPERTENSI
# ============================================================
with tab4:

    st.subheader("Pola Gaya Hidup yang Mempengaruhi Hipertensi")

    if len(rules) == 0:
        st.warning("Jalankan FP-Growth terlebih dahulu.")

    else:
        # Ambil kode item spesifik untuk masing-masing status target secara dinamis
        item_hipertensi = encode_item(TARGET, "Hipertensi")
        item_prehipertensi = encode_item(TARGET, "Prehipertensi")
        
        target_prefix = get_prefix(TARGET)

        # Filter rule yang kesimpulannya (consequents) adalah bagian dari variabel TARGET
        hipertensi_rules = rules[
            rules['consequents'].str.startswith(target_prefix)
        ].reset_index(drop=True)

        # Pisahkan rule berdasarkan kategori target barunya (contoh: SH1, SH2, atau SH3)
        rules_hipertensi = hipertensi_rules[
            hipertensi_rules['consequents'] == item_hipertensi
        ]

        rules_pre = hipertensi_rules[
            hipertensi_rules['consequents'] == item_prehipertensi
        ]

        # =========================
        # RINGKASAN METRIK
        # =========================
        col1, col2 = st.columns(2)
        col1.metric("Rule Hipertensi",    len(rules_hipertensi))
        col2.metric("Rule Prehipertensi", len(rules_pre))

        st.divider()

        # =========================
        # HELPER - LABEL KUALITATIF
        # =========================
        def label_support(val):
            if val >= 0.5:   return "sangat sering"
            elif val >= 0.3: return "cukup sering"
            elif val >= 0.1: return "kadang-kadang"
            else:            return "jarang"

        def label_confidence(val):
            if val >= 0.9:   return "sangat tinggi"
            elif val >= 0.7: return "tinggi"
            elif val >= 0.5: return "cukup"
            else:            return "rendah"

        def label_lift(val):
            if val > 2.0:    return "sangat kuat"
            elif val > 1.5:  return "kuat"
            elif val > 1.0:  return "moderat"
            else:            return "lemah atau tidak signifikan"

        # =========================
        # HELPER - RENDER RULE
        # =========================
        def render_rules_informatif(df_rules, title, mode, max_rules=5):

            st.markdown(f"### {title}")

            if len(df_rules) == 0:
                st.info("Tidak ada rule yang ditemukan untuk kategori ini.")
                return

            for rank, (_, row) in enumerate(
                df_rules.head(max_rules).iterrows(), start=1
            ):
                antecedents = [a.strip() for a in row['antecedents'].split(',')]
                consequent  = row['consequents'].strip()
                sup         = row['support']
                conf        = row['confidence']
                lift        = row['lift']

                # Decode item menggunakan prefix dinamis baru
                faktor_list = [decode_item(a) for a in antecedents]
                konsekuen   = decode_item(consequent)

                # Rangkai faktor dalam kalimat
                if len(faktor_list) == 1:
                    faktor_str = faktor_list[0]
                elif len(faktor_list) == 2:
                    faktor_str = f"{faktor_list[0]} dan {faktor_list[1]}"
                else:
                    faktor_str = (
                        ", ".join(faktor_list[:-1])
                        + f", serta {faktor_list[-1]}"
                    )

                # Kalimat utama
                kalimat = (
                    f"Pasien dengan **{faktor_str}** "
                    f"cenderung diklasifikasikan sebagai **{konsekuen}**. "
                    f"Pola ini ditemukan pada **{sup*100:.1f}%** data "
                    f"({label_support(sup)}), dengan tingkat kepercayaan "
                    f"sebesar **{conf*100:.1f}%** ({label_confidence(conf)}), "
                    f"dan kekuatan hubungan (lift) **{lift:.2f}** "
                    f"yang tergolong **{label_lift(lift)}**."
                )

                # Kalimat interpretasi lift
                if lift > 1.0:
                    interpretasi = (
                        f"Kombinasi faktor tersebut meningkatkan kemungkinan "
                        f"status **{konsekuen}** sebesar **{lift:.2f}x** "
                        f"dibandingkan kejadian acak."
                    )
                else:
                    interpretasi = (
                        "Hubungan antar faktor ini tidak lebih kuat "
                        f"dari kejadian acak (lift <= 1)."
                    )

                # Tampilan kartu
                if mode == "danger":
                    fn = st.error
                elif mode == "warning":
                    fn = st.warning
                else:
                    fn = st.success

                fn(
                    f"**Rule #{rank}**\n\n"
                    f"{kalimat}\n\n"
                    f"{interpretasi}"
                )

                m1, m2, m3 = st.columns(3)
                m1.metric(
                    "Support",    f"{sup:.0%}",
                    help="Frekuensi kemunculan pola dalam dataset"
                )
                m2.metric(
                    "Confidence", f"{conf:.0%}",
                    help="Tingkat kepercayaan rule ini berlaku"
                )
                m3.metric(
                    "Lift",       f"{lift:.4f}",
                    help="Kekuatan hubungan; > 1 berarti signifikan"
                )

                st.markdown("")

        # =========================
        # TAMPILKAN PER KATEGORI
        # =========================
        render_rules_informatif(
            rules_hipertensi,
            "Rule Mengarah ke Hipertensi",
            "danger"
        )

        st.divider()

        render_rules_informatif(
            rules_pre,
            "Rule Mengarah ke Prehipertensi",
            "warning"
        )

        # =========================
        # TABEL RINGKASAN
        # =========================
        st.divider()
        st.markdown("### Ringkasan Semua Rule Hipertensi")

        if len(hipertensi_rules) > 0:
            st.dataframe(
                hipertensi_rules[[
                    'antecedents', 'consequents',
                    'support', 'confidence', 'lift'
                ]],
                use_container_width=True,
                height=350
            )
        else:
            st.warning(
                "Tidak ditemukan rule yang mengarah ke Status_Hipertensi."
            )

        # =========================
        # KESIMPULAN
        # =========================
        st.divider()
        st.markdown("### Kesimpulan")
        st.info(
            """
            Algoritma FP-Growth berhasil menemukan pola asosiasi
            antara faktor gaya hidup dan status hipertensi pasien.

            Metrik evaluasi yang digunakan:
            - Support    : seberapa sering pola muncul dalam data
            - Confidence : tingkat kepercayaan bahwa rule berlaku
            - Lift       : kekuatan hubungan antar faktor (> 1 = signifikan)

            Semakin tinggi nilai lift, semakin kuat hubungan antara
            faktor gaya hidup dan risiko hipertensi yang ditemukan.
            """
        )

# ============================================================
# TAB 5 - PREDIKSI DATA BARU
# ============================================================
with tab5:

    st.subheader("Prediksi Potensi Hipertensi")
    st.caption(
        "Masukkan data gaya hidup pasien untuk dianalisis "
        "menggunakan association rule."
    )

    # =========================
    # INPUT
    # =========================
    col1, col2 = st.columns(2)

    with col1:
        pola_makan = st.selectbox("Pola Makan",     ["Tinggi_Garam", "Rendah_Garam"])
        aktivitas  = st.selectbox("Aktivitas Fisik", ["Aktif", "Tidak_Aktif"])
        merokok    = st.selectbox("Merokok",         ["Ya", "Tidak"])

    with col2:
        stres    = st.selectbox("Stres",      ["Ya", "Tidak"])
        tidur    = st.selectbox("Pola Tidur", ["Cukup", "Kurang"])
        obesitas = st.selectbox("Obesitas",   ["Ya", "Tidak"])

    # =========================
    # BANGUN TRANSAKSI BARU (PREFIX DINAMIS)
    # =========================
    input_map = {
        'Pola_Makan':    pola_makan,
        'Aktivitas_Fisik': aktivitas,
        'Merokok':       merokok,
        'Stres':         stres,
        'Pola_Tidur':    tidur,
        'Obesitas':      obesitas,
    }

    transaksi_baru = [
        encode_item(col, val)
        for col, val in input_map.items()
    ]

    st.markdown("### Data Pasien")
    st.code("\n".join(transaksi_baru), language="text")

    # =========================
    # PROSES ANALISIS
    # =========================
    if st.button("Analisis Potensi Hipertensi"):

        if len(rules) == 0:
            st.warning("Association rule belum tersedia.")

        else:
            matched_rules = []

            for _, row in rules.iterrows():
                antecedents = [a.strip() for a in row['antecedents'].split(',')]
                if all(item in transaksi_baru for item in antecedents):
                    matched_rules.append({
                        'antecedents': antecedents,
                        'consequents': row['consequents'],
                        'support':     row['support'],
                        'confidence':  row['confidence'],
                        'lift':        row['lift']
                    })

            if len(matched_rules) == 0:
                st.info("Tidak ditemukan rule yang cocok.")

            else:
                matched_rules = sorted(
                    matched_rules,
                    key=lambda x: (x['confidence'], x['lift']),
                    reverse=True
                )

                best = matched_rules[0]
                konsekuen = decode_item(best['consequents'])

                st.success("Rule yang Cocok Ditemukan")
                st.markdown("## Hasil Prediksi")

                st.markdown("**Jika pasien memiliki:**")
                for item in best['antecedents']:
                    st.markdown(f"- {decode_item(item)}")

                st.markdown(f"\n**Maka berpotensi:** `{konsekuen}`")

                col1, col2, col3 = st.columns(3)
                col1.metric("Support",    f"{best['support']:.4f}")
                col2.metric("Confidence", f"{best['confidence']:.4f}")
                col3.metric("Lift",       f"{best['lift']:.4f}")

                st.progress(float(best['confidence']))

                st.divider()
                st.markdown("## Interpretasi")

                # Memanfaatkan fungsi decode_item untuk interpretasi kondisi teks pasca-prediksi
                consequent_decoded = decode_item(best['consequents']).lower()
                # st.info(consequent_decoded)

                if "sh1" in consequent_decoded and "sh2" not in consequent_decoded:
                    st.error(
                        "Pasien memiliki pola gaya hidup yang mirip dengan "
                        "pola pasien hipertensi pada dataset. Disarankan "
                        "melakukan pemeriksaan tekanan darah secara rutin "
                        "dan memperbaiki pola hidup."
                    )
                elif "sh2" in consequent_decoded:
                    st.warning(
                        "Pasien memiliki kecenderungan menuju prehipertensi. "
                        "Perlu menjaga pola makan, aktivitas fisik, "
                        "dan kualitas tidur."
                    )
                else:
                    st.success(
                        "Berdasarkan association rule, pasien cenderung "
                        "berada pada kategori Normal."
                    )

                with st.expander("Lihat Semua Rule yang Cocok"):
                    semua_rule = pd.DataFrame(matched_rules)
                    semua_rule['antecedents'] = semua_rule['antecedents'].apply(
                        lambda x: ', '.join([decode_item(i) for i in x])
                    )
                    semua_rule['consequents'] = semua_rule['consequents'].apply(
                        decode_item
                    )
                    st.dataframe(semua_rule, use_container_width=True)
# ============================================================
# FOOTER
# ============================================================
st.divider()
st.caption(
    "Sistem Analisis Hipertensi "
    "Menggunakan FP-Growth & Association Rule"
)
