import pandas as pd
import seaborn as sns
import dataframe_image as dfi
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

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

#Image sample of the data, including the first 5 col + the target col
datasample = collegedata.head().iloc[:, [0, 1, 2, 3, 4, -1]].style
dfi.export(datasample, "dataframe_sample.png", max_cols=5)


#Convert the targets to bool
target_map = {'Dropout': 0, 'Graduate': 1}
collegedata['Target'] = collegedata['Target'].map(target_map)

#Export the cleaned data, disable indexing, keep same delimiter
collegedata.to_csv('cleaned-college-data.csv',index=False, sep=';')

#Split the data into test + training set, 70/30 split
train_data, test_data = train_test_split(
    collegedata,
    test_size=0.3,
    random_state=42,
    stratify=collegedata['Target']
)

#Export the split data sets
train_data.to_csv('training-data.csv',index=False, sep=';')
test_data.to_csv('testing-data.csv', index=False, sep=';')


