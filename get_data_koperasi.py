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
    k.nama AS nama_koperasi, 
    kiu.tahun_usaha AS tahun,
    kiu.modal_sendiri, 
    kiu.modal_luar, 
    kiu.aset, 
    kiu.volume_usaha, 
    kiu.sisa_hasil_usaha AS shu,
    -- jumlah pengurus aktif saat ini (tanpa tahun)
    (SELECT COUNT(*) 
     FROM koperasi_penguruses p 
     WHERE p.koperasi_id = k.id 
       AND p.status_kepengurusan = 'Aktif') AS jumlah_anggota_aktif,
    k.kuk AS KUK
FROM 
    koperasis k
JOIN 
    koperasi_indikator_usahas kiu 
        ON kiu.koperasi_id = k.id
ORDER BY 
    k.id ASC, 
    kiu.tahun_usaha ASC
""" 

cursor.execute(query)

rows = cursor.fetchall()

headers = [i[0] for i in cursor.description]

with open("data_koperasi2.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(headers)
    writer.writerows(rows)

print(f"Data berhasil disimpan ke 'data_koperasi2.csv' ({len(rows)} baris).")

cursor.close()
conn.close()