import pandas as pd
import seaborn as sns
import dataframe_image as dfi
import matplotlib.pyplot as plt

#Read in the data, set the delimiter to ';'
collegedata = pd.read_csv('college-data.csv', sep=";")


#Check the dimensions + first 5 rows
print(collegedata.shape)
print(collegedata.info)

#Drop records with missing values + duplicate records
collegedata = collegedata.dropna().drop_duplicates()

#Drop records whose target outputs are not 'Graduate' or 'Dropout'
collegedata = collegedata[collegedata['Target'] != 'Enrolled']
print(collegedata.shape)
print(collegedata.info)

datasample = collegedata.head().iloc[:, [0, 1, 2, 3, 4, -1]].style
dfi.export(datasample, "dataframe_sample.png", max_cols=5)

#Export the cleaned data, disable indexing, keep same delimiter
collegedata.to_csv('cleaned-college-data.csv',index=False, sep=';')

