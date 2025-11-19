import mysql.connector
import csv

conn = mysql.connector.connect(
    host="localhost",
    user="root",
    database="data_dinkop",
    password=""
)
cursor = conn.cursor()

query = """
SELECT 
    k.id AS koperasi_id,
    k.nik,
    k.nama AS nama_koperasi,
    SUM(kiu.modal_sendiri) AS modal_sendiri,
    SUM(kiu.modal_luar) AS modal_luar,
    SUM(kiu.aset) AS aset,
    SUM(kiu.volume_usaha) AS volume_usaha,
    SUM(kiu.sisa_hasil_usaha) AS shu,
    COUNT(DISTINCT kp.id) AS jumlah_anggota_aktif,
    k.kuk AS KUK
FROM 
    koperasis k
JOIN 
    koperasi_indikator_usahas kiu ON kiu.koperasi_id = k.id
JOIN 
    koperasi_penguruses kp ON kp.koperasi_id = k.id
WHERE
    kp.status_kepengurusan = 'Aktif'
GROUP BY 
    k.id, k.nik, k.nama
ORDER BY 
    k.id ASC;
"""

cursor.execute(query)

rows = cursor.fetchall()

headers = [i[0] for i in cursor.description]

with open("data_koperasi.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(headers)
    writer.writerows(rows)

print(f"Data berhasil disimpan ke 'data_koperasi.csv' ({len(rows)} baris).")

cursor.close()
conn.close()
