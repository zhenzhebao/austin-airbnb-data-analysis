import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json
from wordcloud import WordCloud
from matplotlib.colors import ListedColormap

import nltk
nltk.download('punkt_tab')

from nltk import FreqDist
from nltk.util import ngrams
from nltk.tokenize import MWETokenizer

df=pd.read_csv('/content/drive/MyDrive/Data Analytics/insideairbnb_Austin/listings.csv')

"""## Data Cleaning"""

pd.set_option('display.max_columns', df.shape[1])
#df.head()
#df.info()

"""### Remove Duplicates"""

df.drop_duplicates(inplace=True)

"""### Remove column that is completedly empty

Following columns are removed from dataset:

1.  neighborhood_overview
2.  host_since
3.  host_response_time
4.  host_response_rate
5.  host_acceptance_rate
6.  host_thumbnail_url
7.  host_neighbourhood
8.  host_total_listings_count
9.  host_verifications
10. neighbourhood
11. neighbourhood_group_cleansed
12. bathrooms
13. calendar_updated
14. instant_bookable
"""

df.drop(columns=list(df.count()[df.count()==0].index),inplace=True)
#df.info()

"""### Drop Columns that are not relevant to Data Analysis

Follwing columns are dropped:
1.  ID
2.  listing_url
3.  scrape_id
4.  last_scraped
5.  source
6.  name
7.  description
8.  picture_url
9.  host_url
10.  host_profile_id
11. host_profile_url
12. host_name
13. host_about
14. host_picture_url
15. calendar_last_scraped
16. license
17. host_has_profile_pic
18. host_identity_verified
"""

# license has a lot of missing value and this is not relevant to our analysis
# host has profile pic and host_identity_verified column, almost every value is t not helpful for our analysis
# print(df['host_has_profile_pic'].value_counts())
# print(df['host_identity_verified'].value_counts())


df.drop(columns=['id', 'listing_url','scrape_id','last_scraped','source','name','description','picture_url', 'host_url',
                 'host_profile_id', 'host_profile_url','host_name','host_about','host_picture_url','calendar_last_scraped','license',
                 'host_has_profile_pic','host_identity_verified'],inplace=True)

"""### Correct Data Type"""

df['last_review']=pd.to_datetime(df['last_review'])
df['first_review']=pd.to_datetime(df['first_review'])

# cleanup bathroom text column and rename it to bathroom
df['bathrooms_text']=df['bathrooms_text'].str.lower().str.replace('baths','bath').str.replace('private','').str.replace('shared','')
df['bathrooms_text']=df['bathrooms_text'].str.replace('half-bath','0.5').str.replace('bath','').str.strip()
df['bathrooms_text']=df['bathrooms_text'].astype(float)
df.rename(columns={'bathrooms_text':'bathrooms'},inplace=True)

# correct data type for column host_is_superhost
if df['host_is_superhost'].isna().sum().sum()==0:
   df['host_is_superhost']=df['host_is_superhost'].replace({'t':True,'f':False})

#df.info()

"""### Drop columns that contains same price information

The follwing columns are dropped:
1.  price_quote_price_per_night
2.  price_quote_total_price
3.  minimum_minimum_nights
4.  maximum_maximum_nights
5.  price_quote_raw
"""

### Remove dollar sign and comma from price and convert it to float
df['price']=df['price'].str.replace('$','').str.replace(',','').astype(float)

if abs((df['price'][(df['price'].isna()==False )&(df['price_quote_price_per_night'].isna()==False)]-
    df['price_quote_price_per_night'][(df['price'].isna()==False )&(df['price_quote_price_per_night'].isna()==False)])).sum()==0:
    print('Price and Price Quote Price Per Night is the same')
    # drop rows if both columns contains null value
    df.dropna(subset=['price','price_quote_price_per_night'],how='all',inplace=True)
if df['price'].isna().sum()==0:
   df.drop(columns=['price_quote_price_per_night'],inplace=True)

# conver both column into correct data format
if df[['price_quote_checkin_date','price_quote_checkout_date']].isna().sum().sum()==0:
   df['price_quote_checkin_date']=pd.to_datetime(df['price_quote_checkin_date'])
   df['price_quote_checkout_date']=pd.to_datetime(df['price_quote_checkout_date'])

df_test=df[['price','price_quote_checkin_date','price_quote_checkout_date','price_quote_total_price']][df['price_quote_total_price'].isna()==False]
df_test['calculated_total']=(df_test['price_quote_checkout_date']-df_test['price_quote_checkin_date']).dt.days*df_test['price']
#The dataset has 10005 records, after remove 16 records with nulls in price_quote_total_price column
# we have 9989 records, out these records 7782 records' quote price is the same as calculated total
print('Number of records:',len(df_test))
print('Number of records with same calulated and qouted total:',len(df_test[df_test['calculated_total']==df_test['price_quote_total_price']]))
# The sum of absolute differnce between calculated total and quote total is 140.72, mean is 0.06, maximum is 1.7
# Because the difference is small, therefore price_quote_total_price can be calculated by time period in days times price
#Therefore we will remove price_quote_total_price column
print('Sum of absolute difference:',round((abs(df_test['calculated_total']-df_test['price_quote_total_price'])).sum(),2))
print('Mean of absolute difference:',round((abs(df_test['calculated_total']-df_test['price_quote_total_price'])).sum()/(len(df_test)-len(df_test[df_test['calculated_total']==df_test['price_quote_total_price']])),2))
print('Maximum of absolute difference:',round((abs(df_test['calculated_total']-df_test['price_quote_total_price'])).max(),2))

del df_test
df.drop(columns=['price_quote_total_price'],inplace=True)

# # After explore the price_quote_raw column in detail, most information has been stored in price column
# # Therefore, the price_quote_raw column will be dropped
# def retrieve_fields(n):
#     result=json.loads(n)
#     fields=[]
#     for i in result.keys():
#         #print(i)
#          fields.append(i)
#          #print(result[i])
#          for key in result[i].keys():
#               #print(key)
#               #print(result[i][key])
#               fields.append(key)
#     return fields

# if len(df['price_quote_raw'].apply(retrieve_fields).value_counts())==1:
#    print('All value in price_quote_raw columns has the same fields')

# def flatten_result(n):
#     flattened_result={}
#     result=json.loads(n)
#     for outlier_key in result.keys():
#         if len(result.keys())==1 and type(result[outlier_key])==dict:
#             content=result[outlier_key]
#             #print(content)
#             for key in content.keys():
#                 #print(key)
#                 #print(content[key])
#                 flattened_result.update({key:str(content[key])})
#         else:
#             print(outlier_key)
#             print(result[outlier_key])
#     return flattened_result

# list_of_flatten_result=[]
# flattened_price_quote_raw=df['price_quote_raw'].apply(flatten_result)
# for i in range(len(df)):
#    list_of_flatten_result.append(flattened_price_quote_raw[i])

# price_quote=pd.DataFrame(list_of_flatten_result)
# price_quote.replace('None',np.nan,inplace=True)

# #remove columns that are completely empty
# price_quote.drop(columns=list(price_quote.isna().sum()[price_quote.isna().sum()==len(price_quote)].index),inplace=True)
# # remove currency column as it only have 16 nulls and rest of them are USD
# price_quote.drop(columns=['currency'],inplace=True)

# # covert the column into correct data type
# price_quote['requested_checkin_date']=pd.to_datetime(price_quote['requested_checkin_date'])
# price_quote['requested_checkout_date']=pd.to_datetime(price_quote['requested_checkout_date'])
# price_quote['taxes']=price_quote['taxes'].astype(float)
# price_quote['total_price']=price_quote['total_price'].astype(float)
# price_quote['price_per_night']=round(price_quote['price_per_night'].astype(float),2)

# print(price_quote.info())

# df=pd.merge(df,price_quote,left_index=True,right_index=True)
# del price_quote

# if len(df[df['requested_checkin_date']!=df['price_quote_checkin_date']])==0:
#     print('price_quote_checkin_date and requested_checkin_date is the same')
#     df.drop(columns=['requested_checkin_date'],inplace=True)
# if len(df[df['requested_checkout_date']!=df['price_quote_checkout_date']])==0:
#     print('requested_checkout_date andprice_quote_checkout_date is the same')
#     df.drop(columns=['requested_checkout_date'],inplace=True)

# print(abs(df['price']-df['price_per_night']).sum())
# print(df['raw_price_line_items'][0])
# print(df['raw_price_line_items'][1])
# print(round(abs((df['price_quote_checkout_date']-df['price_quote_checkin_date']).dt.days*df['price']-df['total_price']).sum(),2))

# df[['price','taxes','total_price','is_available','discount_amount','price_per_night','nightly_subtotal','is_monthly_priced',
#     'discounted_subtotal','raw_price_line_items']][(df['taxes'].isna()==False)& (df['discount_amount'].isna()==False)]

if abs((df['minimum_nights'][(df['minimum_nights'].isna()==False) &(df['minimum_minimum_nights'].isna()==False)]-df['minimum_minimum_nights'][(df['minimum_nights'].isna()==False) &(df['minimum_minimum_nights'].isna()==False)])).sum()==0:
   print('minimum_nights and minimum_minimum_nights is the same')
   if len(df[(df['minimum_nights'].isna()==True) &(df['minimum_minimum_nights'].isna()==True)])==df['minimum_nights'].isna().sum():
          df.drop(columns=['minimum_minimum_nights'],inplace=True)

if abs((df['maximum_nights'][(df['maximum_nights'].isna()==False) & (df['maximum_maximum_nights'].isna()==False)]-df['maximum_maximum_nights'][(df['maximum_nights'].isna()==False) & (df['maximum_maximum_nights'].isna()==False)])).sum()==0:
   print('maximum_nights and maximum_maximum_nights is the same')
   if len(df[(df['maximum_nights'].isna()==True) & (df['maximum_maximum_nights'].isna()==True)])==df['maximum_nights'].isna().sum():
          df.drop(columns=['maximum_maximum_nights'],inplace=True)

df.reset_index(drop=True,inplace=True)
df.drop(columns=['price_quote_raw'],inplace=True)

#price_quote_checkin_date, price_quote_checkout_date are not relevant to the analysis, they will be dropped
df.drop(columns=['price_quote_checkin_date','price_quote_checkout_date'],inplace=True)
# maximum_minimum_nights,minimum_maximum_nights,minimum_nights_avg_ntm,maximum_nights_avg_ntm
# these columns related to the calendar rule, the host can set different minimum maximum dates based on reservation date
# these are not relevant to our analysis
df.drop(columns=['maximum_minimum_nights','minimum_maximum_nights','minimum_nights_avg_ntm','maximum_nights_avg_ntm'],inplace=True)

# # reviewed the individual category in room type and property type column, both columns provide similar information
# # if i group the property type column, I will introduce non standard definition and the result will close to room type
# room type and property type has similar information, if i group property type, the result will be closer to room type
# therefore I will keep room type as it has standard definition
# print(df['room_type'].value_counts())
# print(df['property_type'].value_counts())
df.drop(columns=['property_type'],inplace=True)

"""### Drop columns that are highly correlated with each other"""

#these columns are high correlated, therefore only review_scores_rating column is kept
df[['review_scores_rating','review_scores_accuracy','review_scores_cleanliness','review_scores_checkin','review_scores_communication',
'review_scores_location','review_scores_value']].corr()

df.drop(columns=['review_scores_accuracy','review_scores_cleanliness','review_scores_checkin','review_scores_communication',
'review_scores_location','review_scores_value'],inplace=True)

#becuase theese five columns are highly correlated,
#therefore, I will only keep number of reviews column as it has most information
df[['number_of_reviews','number_of_reviews_ltm','number_of_reviews_l30d','number_of_reviews_ly','reviews_per_month']].corr()

# first_review and last_review not related to our analysis
df.drop(columns=['number_of_reviews_ltm','number_of_reviews_l30d','number_of_reviews_ly','reviews_per_month',
                 'first_review','last_review'],inplace=True)

# has_availability will be removed becuase almost every value is t
# availability_eoy, availability_30,availability_60,availability_90,availability_365 are high correlated with each other
# they are not relevant to our analysis therefore all of them will be removed
df['has_availability']=df['has_availability'].str.replace('t','1').str.replace('f','0')
print(df['has_availability'].value_counts())
print(df[['has_availability','availability_eoy','availability_30','availability_60','availability_90','availability_365','price']].corr())

df.drop(columns=['has_availability','availability_eoy','availability_30','availability_60','availability_90','availability_365'],inplace=True)

"""### Categorize the neighboardhood into broader region"""

list_of_zip_codes=df['neighbourhood_cleansed'].value_counts().to_dict()
list_of_zip_codes=list(list_of_zip_codes.keys())

# utilize the information from ATX Things to category each listing into broader region based on the zip
# https://austintexasthings.com/zip$0
zip_region = {
# Central Austin
78701: 'Central Austin',78702: 'Central Austin',78703: 'Central Austin',78704: 'Central Austin',78705: 'Central Austin',
# East Austin
78719: 'East Austin',78721: 'East Austin',78722: 'East Austin',78723: 'East Austin',78724: 'East Austin',78725:'East Austin',
# South & Southeast
78741: 'South & Southeast',78742: 'South & Southeast',78744: 'South & Southeast',78745: 'South & Southeast',78747: 'South & Southeast',
78748: 'South & Southeast',78749: 'South & Southeast',
# North Austin
78751: 'North Austin',78752: 'North Austin',78753: 'North Austin',78754: 'North Austin',78756: 'North Austin',78757: 'North Austin',
78758: 'North Austin',78759: 'North Austin',
# West & Northwest
78726: 'West & Northwest',78727: 'West & Northwest',78728: 'West & Northwest',78729: 'West & Northwest',78730: 'West & Northwest',
78731: 'West & Northwest',78732: 'West & Northwest',78733: 'West & Northwest',78735: 'West & Northwest',78746: 'West & Northwest',
78750: 'West & Northwest',
# Southwest Austin
78736: 'Southwest Austin',78737: 'Southwest Austin',78738: 'Southwest Austin',78739: 'Southwest Austin',
# Far north
78613: 'Far north',78717: 'Far north',
# Suburbs & city fringe
78617: 'Suburbs & city fringe',78652: 'Suburbs & city fringe',78653: 'Suburbs & city fringe',78660: 'Suburbs & city fringe',
78669: 'Suburbs & city fringe',78734: 'Suburbs & city fringe'
}

def zip_code_to_region (n):
    if n in zip_region.keys():
       return zip_region[n]
    else:
      raise Exception ('Unable to find the zip code region mapping')

df['neighbourhood_region']=df['neighbourhood_cleansed'].apply(zip_code_to_region)

plt.figure(figsize=(10,8))
bars=plt.bar(df['neighbourhood_region'].value_counts().index,df['neighbourhood_region'].value_counts())
plt.bar_label(bars,fmt='{:,.0f}',padding=1,fontsize=14)
plt.title('Listings by Region',fontsize=25,pad=15)
plt.ylabel('Number of Listings',fontsize=18,labelpad=10)
plt.xlabel('Region',fontsize=18,labelpad=10)
plt.xticks(rotation=45,ha='right',rotation_mode='anchor',fontsize=14)
plt.tight_layout()

plt.savefig('pic1.png', transparent=True, dpi=300)
plt.show()

df.drop(columns=['neighbourhood_cleansed','latitude','longitude'],inplace=True)

"""### Categorize the Host location"""

df['host_location']=df['host_location'].str.lower().str.strip()
def host_location_categorization(n):
    if type(n)==float:
       return 'Unknown'
    elif n=='austin, tx':
       return 'Austin'
    elif 'tx' in n or 'texas' in n:
       return 'In Texas'
    else:
       return 'Other Locations'
df['host_location_grouped']=df['host_location'].apply(host_location_categorization)
df.drop(columns=['host_location'],inplace=True)

print((df.groupby(by='host_id')['host_location_grouped'].agg('unique').apply(len)>1).sum())
plt.figure(figsize=(8,8))
plt.pie(df.groupby(by='host_id')['host_location_grouped'].agg('first').value_counts(),labels=df.groupby(by='host_id')['host_location_grouped'].agg('first').value_counts().index,
        autopct='%.2f%%',textprops={'fontsize': 18})
plt.title('Host Location',fontsize=25,pad=15)
#plt.legend(loc='lower left',fontsize=18,frameon=False)

plt.tight_layout()
plt.savefig("pic1.png", transparent=True, dpi=300)

plt.show()

# No information is provided about these two columns
df.drop(columns=['estimated_occupancy_l365d','estimated_revenue_l365d'],inplace=True)

#confirm no missing value in these columns and the minimum and maximum value are reasonable
#conver the host time as user or host in years and drop original columns
print("Missing Values")
print('hosts_time_as_user_years:',df['hosts_time_as_user_years'].isna().sum(),'hosts_time_as_user_months:',df['hosts_time_as_user_months'].isna().sum())
print('hosts_time_as_host_years:',df['hosts_time_as_host_years'].isna().sum(),'hosts_time_as_host_months:',df['hosts_time_as_host_months'].isna().sum())
print('Minimum')
print('hosts_time_as_user_years:',df['hosts_time_as_user_years'].min(),'hosts_time_as_user_months:',df['hosts_time_as_user_months'].min())
print('hosts_time_as_host_years:',df['hosts_time_as_host_years'].min(),'hosts_time_as_host_months:',df['hosts_time_as_host_months'].min())
print('Maximum')
print('hosts_time_as_user_years:',df['hosts_time_as_user_years'].max(),'hosts_time_as_user_months:',df['hosts_time_as_user_months'].max())
print('hosts_time_as_host_years:',df['hosts_time_as_host_years'].max(),'hosts_time_as_host_months:',df['hosts_time_as_host_months'].max())

df['hosts_time_as_user']=round((df['hosts_time_as_user_years']+df['hosts_time_as_user_months']/12),2)
df['hosts_time_as_host']=round((df['hosts_time_as_host_years']+df['hosts_time_as_host_months']/12),2)
df.drop(columns=['hosts_time_as_user_years','hosts_time_as_user_months','hosts_time_as_host_years','hosts_time_as_host_months'],inplace=True)

print((df.groupby(by='host_id')['hosts_time_as_user'].agg('unique').apply(len)>1).sum())
plt.figure(figsize=(8,8))
counts,bars,patches=plt.hist(df.groupby(by='host_id')['hosts_time_as_user'].agg('max'),bins=[0,2,4,6,8,10,12,14,16,18])
plt.bar_label(patches,fmt='{:,.0f}',padding=1,fontsize=14)
plt.title("Time as User",fontsize=25,pad=15)
plt.xlabel('Years',fontsize=18,labelpad=10)
plt.ylabel("Number of Hosts",fontsize=18,labelpad=10)
plt.xticks([0,2,4,6,8,10,12,14,16,18],fontsize=14)
plt.yticks(range(0, 1201, 200), fontsize=14)
plt.ylim(0, 1200)

plt.tight_layout()
plt.savefig("pic1.png", transparent=True, dpi=300)
plt.show()

print((df.groupby(by='host_id')['hosts_time_as_host'].agg('unique').apply(len)>1).sum())
plt.figure(figsize=(8,8))
counts,bars,patches=plt.hist(df.groupby(by='host_id')['hosts_time_as_host'].agg('max'),bins=[0,2,4,6,8,10,12,14,16,18])
plt.bar_label(patches,fmt='{:,.0f}',padding=1,fontsize=14)
plt.title("Time as Host",fontsize=25,pad=15)
plt.xlabel('Years',fontsize=18,labelpad=10)
plt.ylabel("Number of Hosts",fontsize=18,labelpad=10)
plt.xticks([0,2,4,6,8,10,12,14,16,18],fontsize=14)
plt.yticks(range(0, 1201, 200), fontsize=14)
plt.ylim(0, 1200)

plt.tight_layout()
plt.savefig("pic1.png", transparent=True, dpi=300)

plt.show()

# hosts_time_as_user and hosts_time_as_host are high correlated, therefore we drop hosts_time_as_user
print(df[['hosts_time_as_user','hosts_time_as_host']].corr())
df.drop(columns=['hosts_time_as_user'],inplace=True)

# confirm calculated_host_listings_count is the sum of calculated_host_listings_count_entire_homes, calculated_host_listings_count_private_rooms
# only 2% records this is not the same, therefore will keep calculated_host_listings_count
'calculated_host_listings_count_shared_rooms'
if df[['calculated_host_listings_count','calculated_host_listings_count_entire_homes','calculated_host_listings_count_private_rooms',
'calculated_host_listings_count_shared_rooms']].isna().sum().sum()==0:
 print(round(len(df[df['calculated_host_listings_count_entire_homes']+df['calculated_host_listings_count_private_rooms']+df['calculated_host_listings_count_shared_rooms']==df['calculated_host_listings_count']])/len(df),2))

df.drop(columns=['calculated_host_listings_count_entire_homes','calculated_host_listings_count_private_rooms',
'calculated_host_listings_count_shared_rooms'],inplace=True)

"""### Remove extreme value in Accommodates column"""

plt.boxplot([df['accommodates'][df['room_type']=='Entire home/apt'],df['accommodates'][df['room_type']=='Private room']
             ,df['accommodates'][df['room_type']=='Hotel room'],df['accommodates'][df['room_type']=='Shared room']],)
plt.title('Number of accommodates acorss different Room Type')
plt.xticks([1,2,3,4,],['Entire home/apt','Private room','Hotel room','Shared room'])
plt.show()

def find_outlier(n):
    Q1=n.quantile(0.25)
    Q3=n.quantile(0.75)
    IQR=Q3-Q1
    Lower_bound=Q1-1.5*IQR
    Upper_bound=Q3+1.5*IQR
    return (Lower_bound,Upper_bound)

# check outlier and removed them for accommodates column by room type
# Entire home/apt
Lower_bound,Upper_bound=find_outlier(df['accommodates'][df['room_type']=='Entire home/apt'])

df_test=df['accommodates'][df['room_type']=='Entire home/apt']
df_test[(df_test<Lower_bound)|(df_test>Upper_bound)].index
df.drop(index=list(df_test[(df_test<Lower_bound)|(df_test>Upper_bound)].index),inplace=True)

# Private room
Lower_bound,Upper_bound=find_outlier(df['accommodates'][df['room_type']=='Private room'])

df_test=df['accommodates'][df['room_type']=='Private room']
df_test[(df_test<Lower_bound)|(df_test>Upper_bound)].index
df.drop(index=list(df_test[(df_test<Lower_bound)|(df_test>Upper_bound)].index),inplace=True)

# Hotel room
Lower_bound,Upper_bound=find_outlier(df['accommodates'][df['room_type']=='Hotel room'])

df_test=df['accommodates'][df['room_type']=='Hotel room']
df_test[(df_test<Lower_bound)|(df_test>Upper_bound)].index
df.drop(index=list(df_test[(df_test<Lower_bound)|(df_test>Upper_bound)].index),inplace=True)

# Shared room
Lower_bound,Upper_bound=find_outlier(df['accommodates'][df['room_type']=='Shared room'])

df_test=df['accommodates'][df['room_type']=='Shared room']
df_test[(df_test<Lower_bound)|(df_test>Upper_bound)]
df.drop(index=list(df_test[(df_test<Lower_bound)|(df_test>Upper_bound)].index),inplace=True)

del df_test
df.reset_index(drop=True,inplace=True)

"""### Remove the extreme value from Price column"""

plt.boxplot(df['price'])
plt.title('Distribution of Price')

plt.show()

Lower_bound,Upper_bound=find_outlier(df['price'])
df.drop(index=df['price'][(df['price']<Lower_bound )| (df['price']>Upper_bound)].index,inplace=True)
df.reset_index(drop=True,inplace=True)

"""### Fill Missing Value"""

# beds
plt.boxplot([df['beds'][(df['beds'].isna()==False) &(df['room_type']=='Entire home/apt')],
             df['beds'][(df['beds'].isna()==False) &(df['room_type']=='Private room')],
             df['beds'][(df['beds'].isna()==False) &(df['room_type']=='Hotel room')],
             df['beds'][(df['beds'].isna()==False) &(df['room_type']=='Shared room')]])
plt.title('Number of Beds per Room Type')
plt.xticks([1,2,3,4],['Entire home/apt','Private room','Hotel room','Shared room'])

plt.show()

df.loc[df['beds'][(df['beds'].isna()==True) & (df['room_type']=='Entire home/apt')].index,'beds']=df['beds'][(df['beds'].isna()==False) & (df['room_type']=='Entire home/apt')].mode()[0]
df.loc[df['beds'][(df['beds'].isna()==True) &(df['room_type']=='Private room')].index,'beds']=df['beds'][(df['beds'].isna()==False) &(df['room_type']=='Private room')].mode()[0]
df.loc[df['beds'][(df['beds'].isna()==True) &(df['room_type']=='Hotel room')].index,'beds']=df['beds'][(df['beds'].isna()==False) &(df['room_type']=='Hotel room')].mode()[0]

df.reset_index(drop=True,inplace=True)

# bedrooms
plt.boxplot([df['bedrooms'][(df['bedrooms'].isna()==False)& (df['room_type']=='Entire home/apt')],
             df['bedrooms'][(df['bedrooms'].isna()==False)& (df['room_type']=='Private room')],
             df['bedrooms'][(df['bedrooms'].isna()==False)& (df['room_type']=='Hotel room')],
             df['bedrooms'][(df['bedrooms'].isna()==False)& (df['room_type']=='Shared room')]
             ])
plt.title('Number of bedrooms per room type')
plt.xticks([1,2,3,4],['Entire home/apt','Private room','Hotel room','Shared room'])

plt.show()

df.loc[df['bedrooms'][(df['bedrooms'].isna()==True)& (df['room_type']=='Entire home/apt')].index,'bedrooms']=df['bedrooms'][(df['bedrooms'].isna()==False)& (df['room_type']=='Entire home/apt')].mode()[0]

#bathrooms
plt.boxplot([df['bathrooms'][(df['bathrooms'].isna()==False)& (df['room_type']=='Entire home/apt')],
             df['bathrooms'][(df['bathrooms'].isna()==False)& (df['room_type']=='Private room')],
             df['bathrooms'][(df['bathrooms'].isna()==False)& (df['room_type']=='Hotel room')],
             df['bathrooms'][(df['bathrooms'].isna()==False)& (df['room_type']=='Shared room')]
             ])
plt.title('Number of bathrooms per room type')
plt.xticks([1,2,3,4],['Entire home/apt','Private room','Hotel room','Shared room'])
plt.show()

df.loc[df['bathrooms'][(df['bathrooms'].isna()==True)& (df['room_type']=='Entire home/apt')].index,'bathrooms']=df['bathrooms'][(df['bathrooms'].isna()==False)& (df['room_type']=='Entire home/apt')].mode()[0]
df.loc[df['bathrooms'][(df['bathrooms'].isna()==True)& (df['room_type']=='Private room')].index,'bathrooms']=df['bathrooms'][(df['bathrooms'].isna()==False)& (df['room_type']=='Private room')].mode()[0]
df.loc[df['bathrooms'][(df['bathrooms'].isna()==True)& (df['room_type']=='Hotel room')].index,'bathrooms']=df['bathrooms'][(df['bathrooms'].isna()==False)& (df['room_type']=='Hotel room')].mode()[0]

# plt.boxplot([df['host_listings_count'][(df['room_type']=='Entire home/apt')],
#              df['host_listings_count'][(df['room_type']=='Private room')],
#              df['host_listings_count'][(df['room_type']=='Hotel room')],
#              df['host_listings_count'][(df['room_type']=='Shared room')]
#              ])
# plt.title('Number of bathrooms per room type')
# plt.xticks([1,2,3,4],['Entire home/apt','Private room','Hotel room','Shared room'])
# plt.show()

# review score rating is in range 1-5 therefore, null value will be filled with 0
print(df['review_scores_rating'].min(),df['review_scores_rating'].max())
df['review_scores_rating']=df['review_scores_rating'].fillna(0)

# # since accommodates, bathrooms, bedrooms, and beds are high correlated
# # therefore we will only keep accommodates column
# # minimum nights and maximum nights are not relevant to our analysis, therefore both columns will be removed
# # remove host id
df[list(df.dtypes[(df.dtypes==int)|(df.dtypes==float)].index)].corr()
df.drop(columns=['host_id','bathrooms','bedrooms','beds','minimum_nights','maximum_nights'],inplace=True)

df.describe()

df[list(df.dtypes[(df.dtypes==int)|(df.dtypes==float)].index)].corr()

"""### Check the Skewness of the data"""

df[list(df.dtypes[(df.dtypes==int)|(df.dtypes==float)].index)].skew()

df.hist()

plt.tight_layout()
plt.show()

"""### Text Mining (Ammenities Column)"""

# clean up the amentities column
def clean_result(n):
  clean_result=json.loads(n)
  if len(clean_result)==0:
     return np.nan
  else:
     return clean_result

df['amenities']=df['amenities'].apply(clean_result)

amenities=[]
for i in range(len(df)):
    if type(df['amenities'][i])==float:
       continue
    else:
      for item in df['amenities'][i]:
          amenities.append(item)

# tokenize all amenities and make it lowercase
amenities_tokens=[]
for i in amenities:
 tokens=nltk.word_tokenize(i)
 #print(tokens)
 lowercase_toekens=[]
 for item in tokens:
     lowercase_toekens.append(item.lower())
 #print(lowercase_toekens)
 amenities_tokens.append(lowercase_toekens)

 # clean up the tokens, only keep alphabets
cleaned_token_for_analysis=[]
for i in amenities_tokens:
   #print(i)
   cleaned_amenities_tokens=[]
   for item in i:
     if item.isalpha()==True:
        cleaned_amenities_tokens.append(item)
   cleaned_token_for_analysis.append(cleaned_amenities_tokens)

def display_term_frequency(n):
    flatten_list=[]
    for item in n:
        #print(item)
        for i in item:
          #print(i)
          flatten_list.append(i)
    term_frequency=pd.DataFrame(FreqDist(flatten_list).most_common(),columns=['Term','Term Frequency'])
    term_frequency.sort_values(by='Term Frequency',ascending=False,inplace=True)
    return term_frequency

# Remove rare terms
term_frequency=display_term_frequency(cleaned_token_for_analysis)
rare_terms_df=term_frequency['Term'][term_frequency['Term Frequency']<=10]
rare_terms_df.reset_index(drop=True,inplace=True)

rare_terms=[]
for i in range(len(rare_terms_df)):
   #print(rare_terms_df[i])
   rare_terms.append(rare_terms_df[i])
rare_terms=set(rare_terms)

def prepare_tokens_for_analysis(raw_tokens,filter_list):
    filtered_tokens=[]
    for item in raw_tokens:
        tokens=[]
        for token in item:
            if token not in filter_list:
               tokens.append(token)
        filtered_tokens.append(tokens)
    return filtered_tokens

token_for_analysis=prepare_tokens_for_analysis(cleaned_token_for_analysis,rare_terms)
# identify the most commmon terms (no stop word is applied)
term_frequency=display_term_frequency(token_for_analysis)
#print(term_frequency.head(40))

# # implement bigram, trigrams and four grams on original tokens to identify multi-word terms
# # Then go through the multi-words and identify the potential stop words

# multi_word_terms=[('carbon','monoxide','alarm'),('first','aid','kit'),('coffee','maker'),
#                   ('air','conditioning'),('hair','dryer'),('fire','extinguisher'),('bed','linens'),('body','soap'),
#                   ('extra','pillows','and','blankets'),('long','term','stays','allowed'),
#                   ('shower','gel'),('water ','kettle'),('smoke','alarm'),('dining','table'),('wine','glasses'),
#                   ('ceiling','fan'),('bbq','grill'),('cooking','basics'),('dedicated','workspace'),
#                   ('cleaning','products'),('private','entrance'),('outdoor','furniture'),
#                   ('baking','sheet'),('pets','allowed'),
#                   # words identified in round 2
#                   ('dishes','and','silverware'),('outdoor','dining','area'),('luggage','dropoff','allowed'),('board','games'),
#                   # free parking and on premises are used to be two words separately, I notice all four words appears together
#                    ('free','parking','on','premises'),('private','patio','or','balcony'),('hot','water','kettle'),
#                   ('central','heating'),('clothing','storage','closet'),('fire','pit'),
#                   ('central','air','conditioning'),('laundromat','nearby'),
#                   ('ethernet','connection'),('exercise','equipment'),('indoor','fireplace'),('gas','stove'),('parking','on','premises'),
#                   ('paid','parking'),('coffee','machine'),('free','dryer','in','unit'),('books','and','reading','material'),
#                   ('free','washer','in','unit'),('city','skyline','view'),('available','at','extra','cost'),('free','dryer','in','building'),
#                   ('outdoor','pool'),('mini','fridge'),('on','premises'),('hot','water'),('on','property'),('hot','tub'),
#                   ('security','cameras'),('clothing','storage'),('private','backyard','fully','fenced'),('sun','loungers'),('drying','rack'),
#                   ('electric','stove'),('ev','charger'),('stainless','steel','oven'),('paid','parking','on','premises'),('amazon','prime'),
#                   ('free','street','parking'),('patio','or','balcony'),('available','during','stay'),('available','upon','request'),
#                   ('available','all','year'),('amazon','prime','video'),('gym','in','building'),('free','driveway','parking','on','premises'),
#                   ('clothing','storage','closet','and','dresser'),('paid','parking','off','premises'),('ping','pong','table'),
#                   ('exterior','security','cameras','on','property'),('single','level','home'),('drying','rack','for','clothing'),
#                   ('stainless','steel','gas','stove'),('portable','fans'),('rice','maker'),('trash','compactor'),('barbecue','utensils'),
#                   ('stainless','steel'),('building','staff'),('drip','coffee','maker'),('standard','cable'),('single','oven'),
#                   ('stainless','steel', 'single','oven'),('free','parking','garage','on','premises'),
#                   ('private','outdoor','pool','available','all','year'),('shared','outdoor','pool','available','all','year'),
#                   ('shared','gym','in','building'),('lake','access'),('garden','view'),('books','and','toys'),('record','player'),
#                   ('bluetooth','sound','system'),('private','backyard'),('shared','pool'),('fully','fenced'),('in','building'),('hbo','max'),
#                   ('pack','n','crib'),('noise','decibel','monitors','on','property'),('host','greets','you'),('not','fully','fenced'),
#                   ('dryer','in','unit'),('split','type','ductless','system'),('free','washer','in','building'),('paid','dryer','in','building'),
#                   ('paid','washer','in','building'),('shared','backyard'),('apple','tv'),('private','hot','tub'),('outdoor','kitchen'),
#                   ('shared','patio','or','balcony'),('private','bbq','grill'),('resort','access'),('housekeeping','available','at','extra','cost'),
#                   ('sound','system'),('cleaning','available','during','stay'),('french','press'),('game','console'),('beach','essentials'),
#                   ('children','s','books','and','toys'),('children','s','dinnerware'),('baby','safety','gates'),('always','at','the','listing'),
#                   ('lock','on','bedroom','door'),('standalone','high','chair','available','upon','request'),('yoga','mat'),('arcade','games'),
#                   ('pack','n','crib','available','upon','request'),('pack','n','crib','always','at','the','listing'),('open','hours'),
#                   ('stainless','steel','electric','stove'),('shared','backyard','fully','fenced'),('outdoor','playground'),('fire','tv'),
#                   ('fast','wifi','mbps'),('open','specific','hours'),('tv','with','standard','cable'),('hdtv','with','amazon','prime','video'),
#                   ('closet','and','dresser'),('hdtv','with','roku'),('wardrobe','and','dresser'),('washer','in','unit'),('hdtv','with','netflix'),
#                   ('window','ac','unit'),('paid','pack','n','crib','available','upon','request'),('premium','cable'),('shared','outdoor','pool'),
#                   ('outdoor','shower'),('bread','maker'),('private','backyard','not','fully','fenced'),('smoking','allowed'),('private','pool'),
#                   ('private','hot','tub','available','all','year'),('courtyard','view'),('pocket','wifi'),('baby','bath'),('outlet','covers'),
#                   ('folding','or','convertible'),('free','carport','on','premises'),('french','press','keurig','coffee','machine'),
#                   ('stainless','steel','double','oven'),('coffee','maker','espresso','machine'),('drip','coffee','maker','keurig'),
#                   ('folding','or','convertible','high','chair'),('paid','street','parking'),('free','residential','garage','on','premises'),
#                   ('ginger','lily','farms'),('paid','street','parking','off','premises'),('available','seasonally','open','specific','hours')]

# Utilize the multi-words I constructed before and the result from bigram, trigram and four gram to determine which words should
# add into stop words list
stop_words=set(['on', 'and','premises', 'gas', 'in', 'unit', 'building', 'at', 'extra', 'cost', 'property', 'fully', 'fenced', 'private',
            'electric', 'stainless', 'steel', 'during', 'stay', 'upon', 'request', 'all', 'year', 'driveway', 'off', 'drip', 'single',
            'garage', 'shared', 'outdoor', 'pack', 'n', 'french', 'press', 's', 'the', 'listing', 'always', 'keurig', 'double', 'espresso',
            'machine', 'residential', 'ginger', 'lily', 'farms', 'folding', 'or', 'convertible', 'high','pocket','paid','free','for',
            'age','years','old','from','am','to','pm','split','type','ductless','system','open','hours','specific','every','day','seasonally',
            'nespresso','ages','standard','premium','street','central','nearby','indoor','dove','tesla','only','gilchrist','soames','london',
            'collection','charcoal','mbps','decibel','level','self','standalone','samsung','entrance','shades','space','spaces','recommendations',
            'ge','portable','a','week','days','whirlpool','induction','living','room','public','goods','heated','rooftop','inch','with','cable',
            'aux','sonos','bosch','available','not','furniture','essentials','bluetooth','frigidaire','lg','nintendo','switch','xbox','one','lot',
            'bose','other','terra','pure','pantene','kitchenaid','malin','goetz','thermador','by','trader','joe','various','brands','provided',
            'kenmore','dr','bronners','bergman','kelly','monday','friday','kirkland','series','x','organic','native','suave','molton','brown',
            'google','home','oil of olay','full size','jbl','alexa','kitchen aid','travel size','galanz','brand','range','of',
            'clothing storage','bronner','sony','olay','wii','aeg','yamaha','radiant','aesop','miele','zline','eco','viking','wolf','no',
            'dacor','bertazzoni','generic','otc','puracy','varies','luxury','everyone','aveda','maytag','organics','vegan',
            'tresemme','smeg','marshall','botanicals','honest','fragrance','liquid'])



tokens_stopword_removed=prepare_tokens_for_analysis(token_for_analysis,stop_words)
term_frequency=display_term_frequency(tokens_stopword_removed)
#print(term_frequency.head(50))


def produce_ngrams(token_for_analysis,ngram_value):
      if int(ngram_value) not in [2,3,4]:
         raise Exception("Unsupport ngram_value, ngram_value must between 2-4")
      ngrams_list=[]
      for i in token_for_analysis:
          #print(i)
          result=list(ngrams(i,int(ngram_value)))
          words=[]
          if int(ngram_value)==2:
             for item in result:
                 words.append(item[0]+' '+item[1])
             ngrams_list.append(words)
          elif int(ngram_value)==3:
              for item in result:
                  words.append(item[0]+' '+item[1]+' '+item[2])
              ngrams_list.append(words)
          elif int(ngram_value)==4:
              for item in result:
                  words.append(item[0]+' '+item[1]+' '+item[2]+' '+item[3])
              ngrams_list.append(words)
      return ngrams_list

#bigram
bigrams=produce_ngrams(tokens_stopword_removed,2)
term_frequency=display_term_frequency(bigrams)
#print(term_frequency.head(50))

#trigrams
trigrams=produce_ngrams(tokens_stopword_removed,3)
term_frequency=display_term_frequency(trigrams)
#print(term_frequency.head(50))

#fourgrams
fourgrams=produce_ngrams(tokens_stopword_removed,4)
term_frequency=display_term_frequency(fourgrams)
#print(term_frequency.head(50))

# updated version of the multi_word terms
multi_word_terms=[('body', 'soap'), ('children', 'books', 'toys'), ('dishes', 'silverware'), ('outlet', 'covers'), ('baking', 'sheet'),
('clothing', 'storage'), ('fire', 'tv'), ('dvd', 'player'), ('smart', 'lock'), ('pool', 'view'), ('ev', 'charger'), ('security', 'cameras'),
('noise', 'monitors'), ('cleaning', 'products'), ('valley', 'view'), ('lake', 'view'), ('beach','view'),
('ethernet', 'connection'), ('patio', 'balcony'), ('hot', 'water', 'kettle'), ('smoke', 'alarm'), ('children', 'playroom'), ('wine', 'glasses'),
('cooking', 'basics'), ('closet', 'dresser'), ('drying', 'rack', 'clothing'), ('mini', 'fridge'), ('dining', 'table'), ('fire', 'extinguisher'),
('bed', 'linens'), ('fire', 'pit'), ('dining', 'area'), ('city', 'skyline', 'view'), ('books', 'reading', 'material'), ('board', 'games'),
('fireplace', 'guards'), ('children', 'dinnerware'), ('smoking', 'allowed'), ('hbo', 'max'), ('barbecue', 'utensils'),
('stationary', 'bike'), ('river', 'view'), ('lake', 'access'), ('trash', 'compactor'), ('hot', 'tub'), ('changing', 'table'), ('window', 'ac'),
('amazon', 'prime'), ('drying', 'rack'), ('courtyard', 'view'), ('apple', 'tv'),('life','size','games'),
('bbq', 'grill'), ('long', 'term', 'stays', 'allowed'), ('amazon', 'prime', 'video'), ('bread', 'maker'), ('record', 'player'),
('valet', 'parking'), ('hair', 'dryer'), ('sun', 'loungers'), ('ping', 'pong', 'table'), ('fast', 'wifi'), ('window', 'guards'),
('arcade', 'games'), ('exterior', 'security', 'cameras'), ('bowling', 'alley'), ('workout', 'bench'), ('game', 'console'),
('water', 'kettle'), ('garden', 'view'), ('resort', 'access'), ('mosquito', 'net'), ('shower', 'gel'), ('lock', 'bedroom', 'door'),
('pillows', 'blankets'), ('park', 'view'), ('baby', 'safety', 'gates'), ('yoga', 'mat'), ('table', 'corner', 'guards'), ('baby', 'bath'),
('pool', 'table'), ('mini', 'golf'), ('pets', 'allowed'), ('wardrobe', 'dresser'),('ironing','board'),('roku','tv'),
('luggage', 'dropoff', 'allowed'), ('baby', 'monitor'), ('movie', 'theater'), ('dedicated', 'workspace'), ('air', 'conditioning'),
('ceiling', 'fan'), ('boat', 'slip'), ('first', 'aid', 'kit'), ('carbon', 'monoxide', 'alarm'), ('coffee', 'maker'), ('rice', 'maker'),
('mountain', 'view'), ('hot', 'water'), ('host', 'greets', 'you'), ('exercise', 'equipment'),('golf','course','view'),('children','bikes'),
('solar','panels'),('beach','access'),('ebike','charger'),('spa','services'),('climbing','wall'),('resort','view'),('marina','view')
# catch the brandname and remove it later or repeated term and standardize it later
,('kitchen','aid'),('body','wash','body','soap'),('coffee','maker','coffee','maker','coffee','coffee'),
('coffee','maker','coffee','maker','coffee'),('coffee','maker','coffee'),('coffee','maker','coffee','maker'),('soap','body','soap'),
('ice','maker','refrigerator'),('convection','oven','oven'),('pool','infinity'),('full','size','refrigerator'),
('conditioner','conditioner'),('body','soap','body','soap'),('travel','size'),('pool','pool'),('oven','oven'),('full','size'),
('shampoo','shampoo')]

mwe_tokenizer=MWETokenizer(multi_word_terms,separator=' ')

multi_word_tokens=[]
for i in tokens_stopword_removed:
    #print(mwe_tokenizer.tokenize(i))
    multi_word_tokens.append(mwe_tokenizer.tokenize(i))

term_frequency=display_term_frequency(multi_word_tokens)
#print(term_frequency.head(50))

#bigram
bigrams=produce_ngrams(multi_word_tokens,2)
term_frequency=display_term_frequency(bigrams)
#print(term_frequency.head(50))

#trigrams
trigrams=produce_ngrams(multi_word_tokens,3)
term_frequency=display_term_frequency(trigrams)
#print(term_frequency.head(50))

#fourgrams
fourgrams=produce_ngrams(multi_word_tokens,4)
term_frequency=display_term_frequency(fourgrams)
#print(term_frequency.head(50))

# clean the tokens by standaridize them and remove stoped words that are multi-word terms
# later on synonyms are used to categorize different items
synonyms={'hdtv':'tv','roku tv':'tv','apple tv':'streaming service','fire tv':'streaming service',
          'netflix':'streaming service','amazon prime video':'streaming service','hulu':'streaming service',
          'roku':'streaming service','hbo max':'streaming service','chromecast':'streaming service',
          'body wash body soap':'bathroom essentials','coffee maker coffee maker coffee coffee':'kitchen equipment',
          'coffee maker coffee maker coffee':'kitchen equipment','coffee maker coffee':'kitchen equipment',
          'coffee maker coffee maker':'kitchen equipment','soap body soap':'bathroom essentials','convection oven oven':'kitchen equipment',
          'ice maker refrigerator':'kitchen equipment','pool infinity':'pool','drying rack clothing':'laundry amenities',
          'full size refrigerator':'kitchen equipment','conditioner conditioner':'bathroom essentials','drying rack':'laundry amenities',
          'body soap body soap':'bathroom essentials','pool pool':'pool','oven oven':'kitchen equipment','shampoo shampoo':'bathroom essentials',
          'ethernet connection':'network connectivity','wifi':'network connectivity','hot water kettle':'kitchen equipment',
          'refrigerator':'kitchen equipment','coffee maker':'kitchen equipment','blender':'kitchen equipment',
          'microwave':'kitchen equipment','stove':'kitchen equipment','oven':'kitchen equipment','dishwasher':'kitchen equipment',
          'freezer':'kitchen equipment','baking sheet':'kitchen equipment','toaster':'kitchen equipment','mini fridge':'kitchen equipment',
          'body soap':'bathroom essentials','conditioner':'bathroom essentials','shower gel':'bathroom essentials','water kettle':'kitchen equipment',
          'shampoo':'bathroom essentials','soap':'bathroom essentials','iron':'laundry amenities','weights':'exercise equipment',
          'hair dryer':'bathroom essentials','window ac':'heating and cooling amenities','fast wifi':'network connectivity',
          'workout bench':'exercise equipment','stationary bike':'exercise equipment','yoga mat':'exercise equipment',
          'climbing wall':'exercise equipment','board games':'recreational activities','ping pong table':'recreational activities',
          'arcade games':'recreational activities','mini golf':'recreational activities','bowling alley':'recreational activities',
          'washer':'laundry amenities','dryer':'laundry amenities','laundromat':'laundry amenities','ironing board':'laundry amenities',
          'children books toys':'children and baby amenities','children playroom':'children and baby amenities','bread maker':'kitchen equipment',
          'children dinnerware':'children and baby amenities','window guards':'children and baby amenities','rice maker':'kitchen equipment',
          'fireplace guards':'children and baby amenities','baby safety gates':'children and baby amenities','elliptical':'exercise equipment',
          'table corner guards':'children and baby amenities','baby bath':'children and baby amenities','treadmill':'exercise equipment',
          'baby monitor':'children and baby amenities','children bikes':'children and baby amenities','crib':'children and baby amenities',
          'changing table':'children and baby amenities','ceiling fan':'heating and cooling amenities','life size games':'recreational activities',
          'heating':'heating and cooling amenities','air conditioning':'heating and cooling amenities','bed linens':'bedding amenities',
          'pillows blankets':'bedding amenities','fans':'heating and cooling amenities','smoke alarm':'safety equipment',
          'carbon monoxide alarm':'safety equipment','fire extinguisher':'safety equipment','first aid kit':'safety equipment',
          'hangers':'clothing storage amenities','closet':'clothing storage amenities','closet dresser':'clothing storage amenities',
          'wardrobe dresser':'clothing storage amenities','wardrobe':'clothing storage amenities','dresser':'clothing storage amenities'}

multi_word_tokens_cleaned=[]
for i in multi_word_tokens:
   #print(i)
   new_token_list=[]
   for item in i:
       #print(item)
       if item in synonyms.keys():
          #print(item)
          new_token_list.append(synonyms[item])
       else:
          new_token_list.append(item)
   multi_word_tokens_cleaned.append(new_token_list)

#term_frequency=display_term_frequency(multi_word_tokens_cleaned)
#print(term_frequency.head(20))

multi_word_tokens_stopword_removed=prepare_tokens_for_analysis(multi_word_tokens_cleaned,stop_words)
term_frequency=display_term_frequency(multi_word_tokens_stopword_removed)
print(term_frequency.head(50))

#bigram
bigrams=produce_ngrams(multi_word_tokens_stopword_removed,2)
term_frequency=display_term_frequency(bigrams)
print(term_frequency.head(50))

#trigrams
trigrams=produce_ngrams(multi_word_tokens_stopword_removed,3)
term_frequency=display_term_frequency(trigrams)
print(term_frequency.head(50))

#fourgrams
fourgrams=produce_ngrams(multi_word_tokens_stopword_removed,4)
term_frequency=display_term_frequency(fourgrams)
print(term_frequency.head(50))

"""### Plot the result (Amenities column)"""

custom_colors = ListedColormap([
    '#1F77B4',  # Blue
    '#194E78',  # Dark blue
    '#236B35',  # Green
    '#704334',  # Brown
    '#963B70',  # Dark pink
    '#414C68',  # Slate blue
    '#782D46',  # Burgundy
    '#633B83',  # Purple
    '#146B73',  # Teal
    '#A52828'   # Red
])

term_frequency=display_term_frequency(multi_word_tokens_stopword_removed)
plt.figure(figsize=(12, 8))

wc = WordCloud(width=1000, height=600,background_color=None,mode='RGBA',colormap=custom_colors,prefer_horizontal=1.0,random_state=42)
wc.generate_from_frequencies(term_frequency.set_index('Term')['Term Frequency'].to_dict())

plt.imshow(wc, interpolation='bilinear')
plt.axis('off')

plt.savefig('pic1.png', transparent=True, dpi=300,bbox_inches='tight', pad_inches=0)
plt.show()

plt.figure(figsize=(12,10))
bars=plt.bar(term_frequency.head(10)['Term'],term_frequency.head(10)['Term Frequency'])
plt.title('Common Amenities',fontsize=25,pad=15)
plt.xlabel('Amenities',fontsize=18,labelpad=10)
plt.ylabel("Frequency",fontsize=18,labelpad=10)
plt.xticks(rotation=45,ha='right',rotation_mode='anchor',fontsize=14)
plt.bar_label(bars,fmt='%.0f', padding=1,fontsize=14)
plt.tight_layout()

plt.savefig('pic1.png', transparent=True, dpi=300)
plt.show()
