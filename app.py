"""
Streamlit App - Prediksi Kesehatan Koperasi
Web application untuk memprediksi kesehatan koperasi menggunakan ML model
Version: 3.0 - with Multi-Year Analysis (Session State Fixed)
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import plotly.graph_objects as go
import plotly.express as px

# Page configuration
st.set_page_config(
    page_title="Prediksi Kesehatan Koperasi",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #555;
        text-align: center;
        margin-bottom: 3rem;
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 1rem;
        text-align: center;
        font-size: 2rem;
        font-weight: bold;
        margin: 2rem 0;
    }
    .sehat {
        background-color: #d4edda;
        color: #155724;
        border: 2px solid #c3e6cb;
    }
    .tidak-sehat {
        background-color: #f8d7da;
        color: #721c24;
        border: 2px solid #f5c6cb;
    }
    </style>
""", unsafe_allow_html=True)

# Load model and scaler
@st.cache_resource
def load_model():
    """Load trained model, scaler, and feature names"""
    try:
        model = joblib.load('models/model.pkl')
        scaler = joblib.load('models/scaler.pkl')
        feature_names = joblib.load('models/feature_names.pkl')
        health_criteria = joblib.load('models/health_criteria.pkl')
        return model, scaler, feature_names, health_criteria
    except FileNotFoundError:
        st.error("❌ Model tidak ditemukan! Silakan train model terlebih dahulu dengan menjalankan train.py")
        st.stop()
    except Exception as e:
        st.error(f"❌ Error loading model: {str(e)}")
        st.stop()

def calculate_derived_features(data):
    """Calculate derived features from input data"""
    derived = {}
    
    # Total Modal
    derived['total_modal'] = data['modal_sendiri'] + data['modal_luar']
    
    # Debt to Equity Ratio
    if data['modal_sendiri'] > 0:
        derived['der'] = data['modal_luar'] / data['modal_sendiri']
    else:
        derived['der'] = 0
    
    # Return on Assets
    if data['aset'] > 0:
        derived['roa'] = (data['shu'] / data['aset']) * 100
    else:
        derived['roa'] = 0
    
    # Profit Margin
    if data['volume_usaha'] > 0:
        derived['profit_margin'] = (data['shu'] / data['volume_usaha']) * 100
    else:
        derived['profit_margin'] = 0
    
    # Assets to Equity Ratio
    if data['modal_sendiri'] > 0:
        derived['aer'] = data['aset'] / data['modal_sendiri']
    else:
        derived['aer'] = 0
    
    # SHU per Anggota
    if data['jumlah_anggota_aktif'] > 0:
        derived['shu_per_anggota'] = data['shu'] / data['jumlah_anggota_aktif']
    else:
        derived['shu_per_anggota'] = 0
    
    # Volume per Anggota
    if data['jumlah_anggota_aktif'] > 0:
        derived['volume_per_anggota'] = data['volume_usaha'] / data['jumlah_anggota_aktif']
    else:
        derived['volume_per_anggota'] = 0
    
    return derived

def format_currency(value):
    """Format number as Indonesian Rupiah"""
    return f"Rp {value:,.0f}".replace(",", ".")

def format_percentage(value):
    """Format number as percentage"""
    return f"{value:.2f}%"

def main():
    # Header
    st.markdown('<div class="main-header">🏦 Prediksi Kesehatan Koperasi</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Sistem Prediksi Kesehatan Koperasi menggunakan Machine Learning</div>', unsafe_allow_html=True)
    
    # Load model
    model, scaler, feature_names, health_criteria = load_model()
    
    # Sidebar - Model Info
    with st.sidebar:
        st.header("ℹ️ Informasi Model")
        st.info(f"""
        **Model yang digunakan:** {type(model).__name__}
        
        **Kriteria Kesehatan:**
        - ROA > {health_criteria['roa_threshold']}%
        - DER < {health_criteria['der_threshold']}
        - Profit Margin > {health_criteria['margin_threshold']}%
        - Minimal {health_criteria['min_criteria']} dari 4 kriteria
        """)
        
        st.markdown("---")
        st.header("📊 Tentang Aplikasi")
        st.write("""
        Aplikasi ini menggunakan model Machine Learning untuk memprediksi 
        kesehatan koperasi berdasarkan data keuangan dan operasional.
        
        **Version:** 3.0  
        **New:** Analisis Multi-Tahun dengan Session State
        """)
    
    # Create tabs
    tab1, tab2 = st.tabs(["📝 Input Manual", "📁 Upload CSV & Analisis"])
    
    # TAB 1: Manual Input
    with tab1:
        st.header("Input Data Koperasi")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("💰 Data Keuangan")
            modal_sendiri = st.number_input(
                "Modal Sendiri (Rp)",
                min_value=0.0,
                value=100000000.0,
                step=1000000.0,
                format="%.0f",
                help="Modal yang berasal dari anggota koperasi"
            )
            
            modal_luar = st.number_input(
                "Modal Luar (Rp)",
                min_value=0.0,
                value=50000000.0,
                step=1000000.0,
                format="%.0f",
                help="Modal yang berasal dari pinjaman/hutang"
            )
            
            aset = st.number_input(
                "Total Aset (Rp)",
                min_value=0.0,
                value=150000000.0,
                step=1000000.0,
                format="%.0f",
                help="Total aset yang dimiliki koperasi"
            )
            
            volume_usaha = st.number_input(
                "Volume Usaha (Rp)",
                min_value=0.0,
                value=200000000.0,
                step=1000000.0,
                format="%.0f",
                help="Total pendapatan/omzet koperasi"
            )
        
        with col2:
            st.subheader("📊 Data Operasional")
            shu = st.number_input(
                "Sisa Hasil Usaha - SHU (Rp)",
                value=20000000.0,
                step=1000000.0,
                format="%.0f",
                help="Keuntungan bersih koperasi (bisa negatif jika rugi)"
            )
            
            jumlah_anggota_aktif = st.number_input(
                "Jumlah Anggota Aktif",
                min_value=1,
                value=100,
                step=1,
                help="Jumlah anggota yang aktif bertransaksi"
            )
            
            kuk = st.selectbox(
                "Klasifikasi Usaha Koperasi (KUK)",
                options=[1, 2, 3, 4],
                index=2,
                format_func=lambda x: {
                    1: "1 - Mikro",
                    2: "2 - Kecil",
                    3: "3 - Menengah",
                    4: "4 - Besar"
                }[x],
                help="Klasifikasi skala usaha koperasi"
            )
        
        # Prediction button
        st.markdown("---")
        predict_btn = st.button("🔮 Prediksi Kesehatan", type="primary", use_container_width=True)
        
        if predict_btn:
            # Prepare input data
            input_data = {
                'modal_sendiri': modal_sendiri,
                'modal_luar': modal_luar,
                'aset': aset,
                'volume_usaha': volume_usaha,
                'shu': shu,
                'jumlah_anggota_aktif': jumlah_anggota_aktif,
                'KUK': kuk
            }
            
            # Calculate derived features
            derived_features = calculate_derived_features(input_data)
            
            # Combine all features
            all_features = {**input_data, **derived_features}
            
            # Create feature DataFrame in correct order
            feature_dict = {col: [all_features[col]] for col in feature_names}
            feature_df = pd.DataFrame(feature_dict)
            
            # Scale features
            feature_scaled = scaler.transform(feature_df)
            
            # Make prediction
            prediction = model.predict(feature_scaled)[0]
            prediction_proba = model.predict_proba(feature_scaled)[0]
            
            # Display results
            st.markdown("---")
            st.header("📊 Hasil Prediksi")
            
            # Prediction result
            if prediction == 1:
                st.markdown(f"""
                <div class="prediction-box sehat">
                    ✅ KOPERASI SEHAT
                    <br>
                    <span style="font-size: 1.2rem;">Confidence: {prediction_proba[1]*100:.2f}%</span>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="prediction-box tidak-sehat">
                    ⚠️ KOPERASI TIDAK SEHAT
                    <br>
                    <span style="font-size: 1.2rem;">Confidence: {prediction_proba[0]*100:.2f}%</span>
                </div>
                """, unsafe_allow_html=True)
            
            # Display derived metrics
            st.subheader("📈 Analisis Rasio Keuangan")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric(
                    "ROA (Return on Assets)",
                    format_percentage(derived_features['roa']),
                    delta="Sehat" if derived_features['roa'] > health_criteria['roa_threshold'] else "Perlu Perhatian",
                    delta_color="normal" if derived_features['roa'] > health_criteria['roa_threshold'] else "inverse"
                )
            
            with col2:
                st.metric(
                    "DER (Debt to Equity)",
                    f"{derived_features['der']:.2f}",
                    delta="Sehat" if derived_features['der'] < health_criteria['der_threshold'] else "Perlu Perhatian",
                    delta_color="normal" if derived_features['der'] < health_criteria['der_threshold'] else "inverse"
                )
            
            with col3:
                st.metric(
                    "Profit Margin",
                    format_percentage(derived_features['profit_margin']),
                    delta="Sehat" if derived_features['profit_margin'] > health_criteria['margin_threshold'] else "Perlu Perhatian",
                    delta_color="normal" if derived_features['profit_margin'] > health_criteria['margin_threshold'] else "inverse"
                )
            
            with col4:
                st.metric(
                    "SHU per Anggota",
                    format_currency(derived_features['shu_per_anggota']),
                    delta="Positif" if derived_features['shu_per_anggota'] > 0 else "Negatif",
                    delta_color="normal" if derived_features['shu_per_anggota'] > 0 else "inverse"
                )
            
            # Detailed analysis
            st.markdown("---")
            st.subheader("📋 Analisis Detail")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Data Input:**")
                st.write(f"- Modal Sendiri: {format_currency(modal_sendiri)}")
                st.write(f"- Modal Luar: {format_currency(modal_luar)}")
                st.write(f"- Total Aset: {format_currency(aset)}")
                st.write(f"- Volume Usaha: {format_currency(volume_usaha)}")
                st.write(f"- SHU: {format_currency(shu)}")
                st.write(f"- Jumlah Anggota: {jumlah_anggota_aktif}")
                st.write(f"- KUK: {kuk}")
            
            with col2:
                st.write("**Rasio Turunan:**")
                st.write(f"- Total Modal: {format_currency(derived_features['total_modal'])}")
                st.write(f"- ROA: {format_percentage(derived_features['roa'])}")
                st.write(f"- DER: {derived_features['der']:.2f}")
                st.write(f"- Profit Margin: {format_percentage(derived_features['profit_margin'])}")
                st.write(f"- AER: {derived_features['aer']:.2f}")
                st.write(f"- SHU per Anggota: {format_currency(derived_features['shu_per_anggota'])}")
                st.write(f"- Volume per Anggota: {format_currency(derived_features['volume_per_anggota'])}")
            
            # Recommendations
            st.markdown("---")
            st.subheader("💡 Rekomendasi")
            
            recommendations = []
            
            if derived_features['roa'] <= health_criteria['roa_threshold']:
                recommendations.append("- **ROA rendah**: Tingkatkan efisiensi penggunaan aset untuk menghasilkan keuntungan")
            
            if derived_features['der'] >= health_criteria['der_threshold']:
                recommendations.append("- **DER tinggi**: Kurangi ketergantungan pada modal luar, tingkatkan modal sendiri")
            
            if derived_features['profit_margin'] <= health_criteria['margin_threshold']:
                recommendations.append("- **Profit Margin rendah**: Optimalkan operasional dan kurangi biaya")
            
            if shu <= 0:
                recommendations.append("- **SHU negatif**: Koperasi mengalami kerugian, perlu evaluasi menyeluruh model bisnis")
            
            if len(recommendations) > 0:
                for rec in recommendations:
                    st.warning(rec)
            else:
                st.success("✅ Koperasi dalam kondisi baik! Pertahankan kinerja ini.")
    
    # TAB 2: Upload CSV with Multi-Year Analysis
    with tab2:
        st.header("Upload File CSV untuk Prediksi Batch & Analisis Multi-Tahun")
        
        st.info("""
        **Format CSV yang diperlukan:**
        - **Kolom wajib:** `modal_sendiri`, `modal_luar`, `aset`, `volume_usaha`, `shu`, `jumlah_anggota_aktif`, `KUK`
        - **Kolom opsional untuk analisis multi-tahun:** `nama_koperasi`, `tahun`
        
        **Contoh format untuk perbandingan multi-tahun:**
        ```
        nama_koperasi,tahun,modal_sendiri,modal_luar,aset,volume_usaha,shu,jumlah_anggota_aktif,KUK
        Koperasi Sejahtera,2021,100000000,50000000,150000000,200000000,20000000,100,2
        Koperasi Sejahtera,2022,120000000,60000000,180000000,250000000,25000000,120,2
        ```
        """)
        
        uploaded_file = st.file_uploader(
            "Pilih file CSV",
            type=['csv'],
            help="File CSV harus memiliki kolom wajib. Tambahkan 'nama_koperasi' dan 'tahun' untuk analisis tren."
        )
        
        if uploaded_file is not None:
            try:
                # Read CSV
                df = pd.read_csv(uploaded_file)
                
                st.success(f"✅ File berhasil diupload! Total data: {len(df)} rows")
                
                # Check if multi-year analysis is possible
                has_nama_koperasi = 'nama_koperasi' in df.columns
                has_tahun = 'tahun' in df.columns
                
                if has_nama_koperasi and has_tahun:
                    st.success("✅ Kolom 'nama_koperasi' dan 'tahun' terdeteksi! Analisis multi-tahun tersedia.")
                elif has_nama_koperasi or has_tahun:
                    st.warning("⚠️ Untuk analisis multi-tahun, diperlukan kolom 'nama_koperasi' DAN 'tahun'")
                
                # Show sample data
                st.subheader("Preview Data")
                st.dataframe(df.head(10))
                
                # Prediction button
                if st.button("🔮 Prediksi Semua Data", type="primary"):
                    with st.spinner("Memproses prediksi..."):
                        # Calculate derived features for all rows
                        for idx, row in df.iterrows():
                            input_data = {
                                'modal_sendiri': row['modal_sendiri'],
                                'modal_luar': row['modal_luar'],
                                'aset': row['aset'],
                                'volume_usaha': row['volume_usaha'],
                                'shu': row['shu'],
                                'jumlah_anggota_aktif': row['jumlah_anggota_aktif'],
                                'KUK': row['KUK']
                            }
                            
                            derived = calculate_derived_features(input_data)
                            
                            for key, value in derived.items():
                                df.at[idx, key] = value
                        
                        # Prepare features
                        X = df[feature_names]
                        X_scaled = scaler.transform(X)
                        
                        # Predict
                        predictions = model.predict(X_scaled)
                        predictions_proba = model.predict_proba(X_scaled)[:, 1]
                        
                        # Add predictions to dataframe
                        df['prediksi'] = predictions
                        df['prediksi_label'] = df['prediksi'].map({1: 'SEHAT', 0: 'TIDAK SEHAT'})
                        df['confidence'] = predictions_proba
                        
                        # Save to session state
                        st.session_state.df_predicted = df.copy()
                        st.session_state.has_nama_koperasi = has_nama_koperasi
                        st.session_state.has_tahun = has_tahun
                        
                        st.success("✅ Prediksi selesai!")
                
                # Check if prediction results exist in session state
                if 'df_predicted' in st.session_state:
                    df = st.session_state.df_predicted.copy()
                    has_nama_koperasi = st.session_state.has_nama_koperasi
                    has_tahun = st.session_state.has_tahun
                    
                    # Summary Statistics
                    st.subheader("📊 Ringkasan Hasil Prediksi")
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric("Total Data", len(df))
                    
                    with col2:
                        sehat_count = (df['prediksi'] == 1).sum()
                        st.metric("Koperasi Sehat", sehat_count, delta=f"{sehat_count/len(df)*100:.1f}%")
                    
                    with col3:
                        tidak_sehat_count = (df['prediksi'] == 0).sum()
                        st.metric("Koperasi Tidak Sehat", tidak_sehat_count, delta=f"{tidak_sehat_count/len(df)*100:.1f}%")
                    
                    with col4:
                        avg_confidence = df['confidence'].mean() * 100
                        st.metric("Rata-rata Confidence", f"{avg_confidence:.1f}%")
                    
                    # Overall visualization - Bar Chart
                    st.markdown("---")
                    st.subheader("📊 Distribusi Kesehatan Koperasi")
                    
                    fig_dist = px.bar(
                        df['prediksi_label'].value_counts().reset_index(),
                        x='prediksi_label',
                        y='count',
                        color='prediksi_label',
                        color_discrete_map={'SEHAT': '#28a745', 'TIDAK SEHAT': '#dc3545'},
                        labels={'prediksi_label': 'Status Kesehatan', 'count': 'Jumlah Koperasi'},
                        title='Distribusi Status Kesehatan Koperasi'
                    )
                    st.plotly_chart(fig_dist, use_container_width=True)
                    
                    # Multi-year analysis if applicable
                    if has_nama_koperasi and has_tahun:
                        st.markdown("---")
                        st.subheader("📈 Analisis Perbandingan Multi-Tahun")
                        
                        # Get list of cooperatives with multiple years
                        koperasi_counts = df['nama_koperasi'].value_counts()
                        multi_year_koperasi = koperasi_counts[koperasi_counts > 1].index.tolist()
                        
                        if len(multi_year_koperasi) > 0:
                            st.success(f"✅ Ditemukan {len(multi_year_koperasi)} koperasi dengan data multi-tahun")
                            
                            # Select cooperatives for comparison
                            selected_koperasi = st.multiselect(
                                "Pilih koperasi untuk perbandingan:",
                                options=multi_year_koperasi,
                                default=multi_year_koperasi[:min(3, len(multi_year_koperasi))],
                                help="Pilih maksimal 5 koperasi untuk perbandingan yang optimal",
                                key="koperasi_selector"
                            )
                            
                            if selected_koperasi:
                                # Filter data for selected cooperatives
                                df_filtered = df[df['nama_koperasi'].isin(selected_koperasi)].copy()
                                df_filtered = df_filtered.sort_values(['nama_koperasi', 'tahun'])
                                
                                # Create tabs for different metrics
                                metric_tab1, metric_tab2, metric_tab3, metric_tab4 = st.tabs([
                                    "📊 Keuangan Dasar", 
                                    "📈 Rasio Keuangan", 
                                    "🏥 Status Kesehatan",
                                    "📋 Tabel Detail"
                                ])
                                
                                with metric_tab1:
                                    st.subheader("Perbandingan Keuangan Dasar")
                                    
                                    # Modal Sendiri
                                    fig1 = px.bar(
                                        df_filtered,
                                        x='tahun',
                                        y='modal_sendiri',
                                        color='nama_koperasi',
                                        barmode='group',
                                        title='Perbandingan Modal Sendiri per Tahun',
                                        labels={'modal_sendiri': 'Modal Sendiri (Rp)', 'tahun': 'Tahun'}
                                    )
                                    st.plotly_chart(fig1, use_container_width=True)
                                    
                                    # Aset
                                    fig2 = px.bar(
                                        df_filtered,
                                        x='tahun',
                                        y='aset',
                                        color='nama_koperasi',
                                        barmode='group',
                                        title='Perbandingan Total Aset per Tahun',
                                        labels={'aset': 'Total Aset (Rp)', 'tahun': 'Tahun'}
                                    )
                                    st.plotly_chart(fig2, use_container_width=True)
                                    
                                    # SHU
                                    fig3 = px.bar(
                                        df_filtered,
                                        x='tahun',
                                        y='shu',
                                        color='nama_koperasi',
                                        barmode='group',
                                        title='Perbandingan SHU per Tahun',
                                        labels={'shu': 'SHU (Rp)', 'tahun': 'Tahun'}
                                    )
                                    st.plotly_chart(fig3, use_container_width=True)
                                
                                with metric_tab2:
                                    st.subheader("Perbandingan Rasio Keuangan")
                                    
                                    # ROA
                                    fig4 = px.line(
                                        df_filtered,
                                        x='tahun',
                                        y='roa',
                                        color='nama_koperasi',
                                        markers=True,
                                        title='Tren ROA (Return on Assets) per Tahun',
                                        labels={'roa': 'ROA (%)', 'tahun': 'Tahun'}
                                    )
                                    fig4.add_hline(
                                        y=health_criteria['roa_threshold'], 
                                        line_dash="dash", 
                                        line_color="red",
                                        annotation_text=f"Threshold: {health_criteria['roa_threshold']}%"
                                    )
                                    st.plotly_chart(fig4, use_container_width=True)
                                    
                                    # DER
                                    fig5 = px.line(
                                        df_filtered,
                                        x='tahun',
                                        y='der',
                                        color='nama_koperasi',
                                        markers=True,
                                        title='Tren DER (Debt to Equity Ratio) per Tahun',
                                        labels={'der': 'DER', 'tahun': 'Tahun'}
                                    )
                                    fig5.add_hline(
                                        y=health_criteria['der_threshold'], 
                                        line_dash="dash", 
                                        line_color="red",
                                        annotation_text=f"Threshold: {health_criteria['der_threshold']}"
                                    )
                                    st.plotly_chart(fig5, use_container_width=True)
                                    
                                    # Profit Margin
                                    fig6 = px.line(
                                        df_filtered,
                                        x='tahun',
                                        y='profit_margin',
                                        color='nama_koperasi',
                                        markers=True,
                                        title='Tren Profit Margin per Tahun',
                                        labels={'profit_margin': 'Profit Margin (%)', 'tahun': 'Tahun'}
                                    )
                                    fig6.add_hline(
                                        y=health_criteria['margin_threshold'], 
                                        line_dash="dash", 
                                        line_color="red",
                                        annotation_text=f"Threshold: {health_criteria['margin_threshold']}%"
                                    )
                                    st.plotly_chart(fig6, use_container_width=True)
                                
                                with metric_tab3:
                                    st.subheader("Perbandingan Status Kesehatan per Tahun")
                                    
                                    # Status kesehatan over time
                                    df_filtered['prediksi_numeric'] = df_filtered['prediksi']
                                    
                                    fig7 = px.bar(
                                        df_filtered,
                                        x='tahun',
                                        y='prediksi_numeric',
                                        color='nama_koperasi',
                                        barmode='group',
                                        title='Status Kesehatan per Tahun (1 = Sehat, 0 = Tidak Sehat)',
                                        labels={'prediksi_numeric': 'Status', 'tahun': 'Tahun'}
                                    )
                                    st.plotly_chart(fig7, use_container_width=True)
                                    
                                    # Confidence over time
                                    fig8 = px.line(
                                        df_filtered,
                                        x='tahun',
                                        y='confidence',
                                        color='nama_koperasi',
                                        markers=True,
                                        title='Confidence Score per Tahun',
                                        labels={'confidence': 'Confidence', 'tahun': 'Tahun'}
                                    )
                                    st.plotly_chart(fig8, use_container_width=True)
                                    
                                    # Summary per cooperative
                                    st.subheader("📋 Ringkasan Per Koperasi")
                                    for kop in selected_koperasi:
                                        with st.expander(f"**{kop}**"):
                                            kop_data = df_filtered[df_filtered['nama_koperasi'] == kop].sort_values('tahun')
                                            
                                            # Show trend
                                            tahun_awal = kop_data.iloc[0]['tahun']
                                            tahun_akhir = kop_data.iloc[-1]['tahun']
                                            status_awal = kop_data.iloc[0]['prediksi_label']
                                            status_akhir = kop_data.iloc[-1]['prediksi_label']
                                            
                                            col_a, col_b = st.columns(2)
                                            with col_a:
                                                st.metric(f"Status {tahun_awal}", status_awal)
                                            with col_b:
                                                st.metric(f"Status {tahun_akhir}", status_akhir)
                                            
                                            # Show yearly summary
                                            summary_cols = ['tahun', 'prediksi_label', 'roa', 'der', 'profit_margin', 'confidence']
                                            st.dataframe(kop_data[summary_cols], use_container_width=True)
                                
                                with metric_tab4:
                                    st.subheader("📋 Tabel Detail Lengkap")
                                    
                                    display_cols = [
                                        'nama_koperasi', 'tahun', 'modal_sendiri', 'modal_luar', 
                                        'aset', 'volume_usaha', 'shu', 'roa', 'der', 
                                        'profit_margin', 'prediksi_label', 'confidence'
                                    ]
                                    st.dataframe(df_filtered[display_cols], use_container_width=True)
                        
                        else:
                            st.info("ℹ️ Tidak ada koperasi dengan data multi-tahun. Setiap koperasi hanya memiliki 1 data.")
                    
                    # Show all results table
                    st.markdown("---")
                    st.subheader("📋 Tabel Hasil Prediksi Lengkap")
                    
                    # Add search/filter functionality
                    col_search1, col_search2, col_search3 = st.columns(3)
                    
                    with col_search1:
                        if has_nama_koperasi:
                            search_nama = st.text_input(
                                "🔍 Cari Nama Koperasi",
                                placeholder="Ketik nama koperasi...",
                                help="Cari berdasarkan nama koperasi (case-insensitive)"
                            )
                        else:
                            search_nama = ""
                    
                    with col_search2:
                        if has_tahun:
                            tahun_options = ['Semua'] + sorted(df['tahun'].unique().tolist())
                            filter_tahun = st.selectbox(
                                "📅 Filter Tahun",
                                options=tahun_options,
                                help="Filter berdasarkan tahun tertentu"
                            )
                        else:
                            filter_tahun = "Semua"
                    
                    with col_search3:
                        filter_status = st.selectbox(
                            "🏥 Filter Status Kesehatan",
                            options=['Semua', 'SEHAT', 'TIDAK SEHAT'],
                            help="Filter berdasarkan status kesehatan"
                        )
                    
                    # Apply filters
                    df_display = df.copy()
                    
                    # Filter by nama koperasi
                    if has_nama_koperasi and search_nama:
                        df_display = df_display[
                            df_display['nama_koperasi'].str.contains(search_nama, case=False, na=False)
                        ]
                    
                    # Filter by tahun
                    if has_tahun and filter_tahun != 'Semua':
                        df_display = df_display[df_display['tahun'] == filter_tahun]
                    
                    # Filter by status
                    if filter_status != 'Semua':
                        df_display = df_display[df_display['prediksi_label'] == filter_status]
                    
                    # Show filtered count
                    if len(df_display) < len(df):
                        st.info(f"📊 Menampilkan {len(df_display)} dari {len(df)} data (filtered)")
                    else:
                        st.info(f"📊 Menampilkan semua {len(df)} data")
                    
                    # Prepare display columns
                    display_cols = ['modal_sendiri', 'modal_luar', 'aset', 'volume_usaha', 'shu', 
                                  'roa', 'der', 'profit_margin', 'prediksi_label', 'confidence']
                    
                    if has_nama_koperasi:
                        display_cols = ['nama_koperasi'] + display_cols
                    if has_tahun:
                        display_cols = display_cols[:1] + ['tahun'] + display_cols[1:] if has_nama_koperasi else ['tahun'] + display_cols
                    
                    # Display filtered dataframe
                    st.dataframe(df_display[display_cols], use_container_width=True, height=400)
                    
                    # Show message if no results
                    if len(df_display) == 0:
                        st.warning("⚠️ Tidak ada data yang sesuai dengan filter. Coba ubah kriteria pencarian.")
                    
                    # Download results (original or filtered)
                    st.markdown("---")
                    
                    col_dl1, col_dl2 = st.columns(2)
                    
                    with col_dl1:
                        # Download filtered data
                        csv_filtered = df_display.to_csv(index=False)
                        st.download_button(
                            label=f"📥 Download Data Terfilter ({len(df_display)} rows)",
                            data=csv_filtered,
                            file_name="hasil_prediksi_filtered.csv",
                            mime="text/csv",
                            use_container_width=True
                        )
                    
                    with col_dl2:
                        # Download all data
                        csv_all = df.to_csv(index=False)
                        st.download_button(
                            label=f"📥 Download Semua Data ({len(df)} rows)",
                            data=csv_all,
                            file_name="hasil_prediksi_lengkap.csv",
                            mime="text/csv",
                            use_container_width=True
                        )
                
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
                st.info("Pastikan CSV memiliki kolom: modal_sendiri, modal_luar, aset, volume_usaha, shu, jumlah_anggota_aktif, KUK")

if __name__ == "__main__":
    main()