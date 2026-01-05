import pandas as pd
import numpy as np
import os

def prepare_multi_instance_excel(file_name):
    if not os.path.exists(file_name):
        print(f"HATA: '{file_name}' dosyası bulunamadı! Lütfen Excel dosyasının adını kontrol edin.")
        return None

    try:
        df = pd.read_excel(file_name, engine='openpyxl')
        print(f"--- '{file_name}' başarıyla okundu. ---")
    except Exception as e:
        print(f"Excel okuma hatası: {e}. Lütfen dosyanın açık olmadığından emin olun.")
        return None
    

    structured_data = df.groupby(['Instance', 'InstanceName', 'Job'])['Time'].sum().reset_index()
    structured_data.rename(columns={'Job': 'Job_ID', 'Time': 'p_j'}, inplace=True)
    
  
    np.random.seed(42) 
    
  
    structured_data['L_j'] = np.random.choice([0, 1], size=len(structured_data), p=[0.6, 0.4])
    
    
    is_priority = np.random.choice([0, 1], size=len(structured_data), p=[0.8, 0.2])
    random_weights = np.random.choice([50, 80, 100], size=len(structured_data))
    structured_data['w_j'] = is_priority * random_weights
    
  
    output_name = "82_Instances_Problem_Data.xlsx"
    structured_data.to_excel(output_name, index=False)
    
    print(f"--- İşlem Tamamlandı! ---")
    print(f"82 adet Instance işlendi ve '{output_name}' dosyası oluşturuldu.")
    return structured_data

final_multi_data = prepare_multi_instance_excel('jobshop.xlsx')