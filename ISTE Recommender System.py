#!/usr/bin/env python
# coding: utf-8

# In[70]:


import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


# In[2]:


students = pd.read_csv("students_data.csv")
workshop=pd.read_csv("workshop.csv")


# In[3]:


students.head()


# In[4]:


workshop.head()


# In[5]:


students["Interests"].unique()


# In[6]:


#students['Interests'] = students['Interests'].str.split(', ')  # Convert string to list
#students_exploded =students.explode('Interests').reset_index(drop=True)

#print(students.head())


# In[7]:


#students_exploded =students.explode('Interests').reset_index(drop=True)


# In[8]:


print(students.columns)


# In[9]:


if 'Interests' not in students.columns:
    print("Column 'Interests' is missing!")


# In[10]:


students['Interests'] = students['Interests'].apply(lambda x: x.split(', ') if isinstance(x, str) else x)
students_exploded = students.explode('Interests').reset_index(drop=True)
print(students_exploded)


# In[11]:


students['Branch'] = students['Branch'].apply(lambda x: x.split(', ') if isinstance(x, str) else x)
Branch_exploded = students.explode('Branch').reset_index(drop=True)
Branch_exploded


# In[12]:


#One-hot Encoding
students_encoded = pd.get_dummies(students_exploded, columns=['Interests','Branch'])
students_final = students_encoded.groupby(['Name', 'Registration Number']).sum().reset_index()
print("\nOne-Hot Encoded DataFrame:")
print(students_final.head())


# In[13]:


from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics.pairwise import cosine_similarity


# In[14]:


#similarity_matrix = cosine_similarity(students_final["Interests_AIML"].to_numpy().reshape(-1, 1))
#similarity_matrix


# In[21]:


df = students_final.iloc[:,2:]


# In[22]:


sim_matrix = pd.DataFrame(cosine_similarity(df))


# In[23]:


sim_matrix


# In[25]:


workshop['tags'] = workshop['tags'].apply(lambda x: x.split(', ') if isinstance(x, str) else x)
workshop_exploded = workshop.explode('tags').reset_index(drop=True)
print(workshop_exploded)


# In[26]:


workshop_encoded = pd.get_dummies(workshop_exploded, columns=['tags'])
workshop_final = workshop_encoded.groupby(['title']).sum().reset_index()
print("\nOne-Hot Encoded DataFrame:")
print(workshop_final.head())


# In[27]:


df = workshop_final.iloc[:,2:]


# In[42]:


sim_matrix2 = pd.DataFrame(cosine_similarity(df))
sim_matrix2 


# In[46]:


#filtered_matrix = pd.DataFrame(np.where(sim_matrix2 >= 0.5, sim_matrix2, 0))
#filtered_matrix


# In[64]:


#new_user_similarity = sim_matrix2


# In[ ]:




