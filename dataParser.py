import streamlit as st
import pandas as pd
import folium
import numpy as np
import matplotlib.pyplot as plt
from streamlit_folium import st_folium
from math import radians, cos, sin, asin, sqrt

locPath = './Data/Location.csv'
accPath = './Data/Linear Acceleration.csv'
locDF = pd.read_csv(locPath)
accDF = pd.read_csv(accPath)

#Haversinen kaava
def haversine(lon1, lat1, lon2, lat2):
    # Desimaalit radiaaneiksi
    lon1, lat1, lon2, lat2 = map(radians, [lon1,lat1,lon2,lat2])

    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * asin(sqrt(a))
    r = 6371 #Maan säde kilometreinä
    return c*r 

#Fourier-suodatus
def fourier_filter(data):
    average = np.mean(data['Linear Acceleration y (m/s^2)'])
    average_signal = data['Linear Acceleration y (m/s^2)']-average

    N = len(data['Time (s)'])

    fourier = np.fft.fft(average_signal,N)
    fourier_filt = fourier.copy()

    #Suodatetaan tehospektristä pois alle 10 000 dB tehoiset taajuudet
    psd = fourier*np.conj(fourier)/N
    fourier_filt[psd<10000] = 0
    
    psd_filt = fourier_filt*np.conj(fourier_filt)/N
    freq = 1/(dt*N)*np.arange(N)
    L = np.arange(1,np.floor(N/2),dtype='int')
    
    #Palautetaan suodatettu signaali
    signal_filt = np.fft.irfft(fourier_filt,n=N).real   

    #Kootaan dataframe ??????
    filtered_df = pd.DataFrame({
        "Acceleration": signal_filt[0:N],
        "Time": data['Time (s)']
    })
    return filtered_df

#Fourier-muunnos raakaa tehospektriä varten
def fourier_raw(data):
    average = np.mean(data['Linear Acceleration y (m/s^2)'])
    average_signal = data['Linear Acceleration y (m/s^2)']-average

    N = len(data['Time (s)'])
    dt = data['Time (s)'][1]-data['Time (s)'][0]

    fourier = np.fft.fft(average_signal,N)
    psd = fourier*np.conj(fourier)/N
    
    freq = 1/(dt*N)*np.arange(N)
    L = np.arange(1,np.floor(N/2),dtype='int')
    PSD = np.array([freq[L],psd[L].real])
    PSD_df = pd.DataFrame({
        "Frequency": PSD[0,:],
        "Power": PSD[1,:]
    })
    #Suodatetaan taajuudet 1-5 Hz välille
    df_trimmed = PSD_df[(PSD_df["Frequency"] >= 1) & (PSD_df["Frequency"] <= 5)]
    return df_trimmed


#Alustetaan tyhjät sarakkeet dataframeen
locDF['dist'] = np.zeros(len(locDF)) #Etäisyys pisteiden välillä
locDF['time_diff'] = np.zeros(len(locDF)) #Aika pisteiden välillä

#Lasketaan etäisyys ja nopeus
for i in range(len(locDF)-1):
    #Tämä on kahden peräkkäisen pisteen välimatka
    locDF.loc[i, 'dist'] = haversine(locDF['Longitude (°)'][i], locDF['Latitude (°)'][i], locDF['Longitude (°)'][i+1], locDF['Latitude (°)'][i+1])*1000
    #Lasketaan myös peräkkäisten pisteiden välinen aika
    locDF.loc[i, 'time_diff'] = locDF['Time (s)'][i+1] - locDF['Time (s)'][i]
    locDF['velocity'] = locDF['dist']/locDF['time_diff']
    locDF['tot_dist'] = np.cumsum(locDF['dist'])

#Kiihtyvyyskäyrä (y-akseli sopi parhaiten)
# st.line_chart(accDF, x = 'Time (s)', y = 'Linear Acceleration y (m/s^2)', y_label = 'Acceleration y', x_label = 'Time')

# Visualisointi 

#Tekstit
st.title("Liikuntaraportti")
st.write("Askelmäärä laskettuna suodatuksen avulla:")
st.write("Askelmäärä laskettuna Fourier-analyysin avulla:")
st.write("Keskinopeus: %0.2f" % round(locDF['Velocity (m/s)'].mean(), 2), 'm/s')
st.write("Kokonaismatka: %0.2f" % round(locDF['tot_dist'].iloc[-1], 2), 'm')

#Suodatettu kiihtyvyyskäyrä
st.title("Suodatettu kiihtyvyyskäyrä (y-akselilla)")
filt_accDF = fourier_raw(accDF)

signal_filt = np.fft.irfft(filt_accDF['Frequency'],n=len(filt_accDF)).real   
#Kootaan dataframe ??????
filtered_df = pd.DataFrame({
    "Acceleration": signal_filt[0:len(filt_accDF)],
    "Time": accDF['Time (s)']
})
st.line_chart(filtered_df, x = 'Time', y = 'Acceleration', y_label = 'Kiihtyvyys (m/s^2)', x_label = 'Aika (s)')


#Fourier-muunnoksen visualisointi
psd = fourier_raw(accDF)
st.title("Tehospektri")
st.line_chart(psd, x = 'Frequency', y = 'Power', y_label = 'Teho (dB)', x_label = 'Frequency')

#Karttakuva
st.title('Karttakuva')
st.write("Reitti on hieman epätarkka. Puhelin näyttäisi kadottaneen suuren osan GPS-tarkkuudesta alikulun kohdalla. (Reitti kuljettu myötäpäivään)")
start_lat = locDF['Latitude (°)'].mean()
start_lon = locDF['Longitude (°)'].mean()
map = folium.Map(location = [start_lat,start_lon], zoom_start = 14)
folium.PolyLine(locDF[['Latitude (°)', 'Longitude (°)']], color = 'red', weight = 2.5, opacity = 1).add_to(map)
st_map = st_folium(map, width=900, height=650)