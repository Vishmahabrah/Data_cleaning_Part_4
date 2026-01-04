#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


# In[2]:


dataset_path=r"/Users/pritamkumarsaha/Downloads/Python Datasets/House_price_pred/train.csv"
df=pd.read_csv(dataset_path)
df


# In[3]:


df.shape


# In[4]:


df.head()


# In[31]:


cat_vars=df.select_dtypes(include="object")
cat_vars.head()


# In[6]:


miss_val_per = cat_vars.isnull().mean()*100
miss_val_per


# In[35]:


drop_vars = ['Alley','FireplaceQu','PoolQC','Fence','MiscFeature']

cat_vars.drop(columns=drop_vars, axis=1, inplace=True, errors="ignore")

cat_vars.shape


# In[39]:


isnull_per = cat_vars.isnull().mean()*100
miss_vars = isnull_per[isnull_per > 0].keys()
miss_vars


# **DROP NULL COLUMNS**

# In[40]:


cat_vars['MasVnrType'].fillna("missing")


# In[41]:


cat_vars["MasVnrType"].mode()


# In[42]:


cat_vars['MasVnrType'].value_counts()


# In[43]:


cat_vars['MasVnrType'].fillna(cat_vars['MasVnrType'].mode()[0])


# In[44]:


for var in miss_vars:
    cat_vars[var].fillna(cat_vars[var].mode()[0])
    print(var,'=',cat_vars[var].mode()[0])


# In[45]:


cat_vars.isnull().sum()


# In[50]:


plt.figure(figsize=(16,9))
for i, var in enumerate(miss_vars):
    plt.subplot(4,3,i+1)
    plt.hist(cat_vars[var],label='Imput')
    plt.hist(df[var].dropna(),label='Original')
    plt.legend()


# In[53]:


df.update(cat_vars)

# Drop columns only if they exist
df.drop(columns=drop_vars, inplace=True, errors="ignore")


# In[54]:


df.select_dtypes(include='object').isnull().sum()


# In[ ]:




