# %%
import ast
import datetime
import json
import re
import string
import time
import warnings
from collections import Counter
from ast import literal_eval

import matplotlib.pyplot as plt
import nltk
import numpy as np
import optuna
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
from PIL import Image
from lightgbm import LGBMClassifier
from mpl_toolkits.mplot3d import Axes3D
from nltk.corpus import stopwords
from plotly.subplots import make_subplots
from scipy import stats
from scipy.stats import chi2_contingency, f_oneway
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    LabelEncoder,
    MultiLabelBinarizer,
    OneHotEncoder,
    StandardScaler,
)
from textblob import TextBlob
from wordcloud import WordCloud
from xgboost import XGBClassifier
from mlxtend.frequent_patterns import apriori
from mlxtend.preprocessing import TransactionEncoder
from sklearn.multioutput import MultiOutputClassifier

# %%
data = pd.read_csv('image_database.csv')
data['date'] = pd.to_datetime(data['date'])
data.head()

# %%
info_data = pd.DataFrame({
    'data_type': data.dtypes,
    'missing values': data.isnull().sum(),
    'unique values': data.nunique(),
    'duplicated values': data.duplicated().sum()
})

print(f'data shape: {data.shape}')
print(f'data details:')
info_data

# %% [markdown]
# ## Explore missing values and Impute

# %%
missing_percentage = (data.isnull().sum() / len(data)) * 100
missing_percentage = missing_percentage[missing_percentage > 0].sort_values(ascending=False)

print(missing_percentage)

sns.barplot(x=missing_percentage.index, y=missing_percentage.values)
plt.title("empty values ratio in each column")
plt.ylabel("percentage")
plt.show()

# %% [markdown]
# the `faces_label` feature has the most missing percentage, hence meaning there it almost 30% of the images have photog of persons, but we are going to investigate further, in case there are values gone missing by mistake
# 
# for the `text` feature, we can say that  about 30% from the images it is a photo for a document
# 
# but for the `objects_label` feature, we will try to impute it depending on the rest of the features in the data
# 
# and we can simply drop the `caption` and `feature` missing value row, because it is only one value

# %%
data['text'] = data['text'].fillna('no_text')
data = data.dropna(subset=['caption', 'feature'])

# %%
mistaken_empty_faces_label = data[(data['faces_label'].isna()) & (data['total_faces'] >= 1)]

print(f"Found {len(mistaken_empty_faces_label)} rows with missing persons but faces >= 1:")

# %% [markdown]
# then there are indeed values gone missing by mistake, we are goring to impute it with the most common `persons` value

# %%

total_persons = [person.strip() for persons_list in data['faces_label'].dropna() for person in str(persons_list).split(",")]
total_persons = pd.DataFrame(Counter(total_persons).most_common(), columns=['Person', 'Count'])

fig = px.bar(total_persons, 
             x='Count', 
             y='Person',
             orientation='h',
             color='Count',
             color_continuous_scale='Viridis')

fig.update_layout(yaxis={'categoryorder':'total ascending'},
                 height=600,
                 xaxis_title="total appearance",
                 yaxis_title="person name")
fig.show()

# %%
data[data['faces_label'].isnull()]['total_faces'].unique()

# %% [markdown]
# we can see that the missing person name happen to correlate with having one face (*`1` as a value for `total_faces`*) or no face at all (*`0` as a value for `total_faces`*)

# %%
mask = data['faces_label'].isnull() & (data['total_faces'] == 1)
data.loc[mask, 'faces_label'] = 'robin'

data['faces_label'] = data['faces_label'].fillna('no_person')

# %% [markdown]
# we fill the empty cells in the `persons` column with the most frequent person name, which is `robin`, if and only if the `total_faces` is equal to `1`, and the rest of the missing values with `no_person`

# %%
missing_objects = data[data["objects_label"].isnull()].head(20)

plt.figure(figsize=(15, 10))

for i, (idx, row) in enumerate(missing_objects.iterrows(), 1):
    col_num = i
    if i == 11:
        plt.tight_layout()
        plt.show()
        plt.figure(figsize=(15, 10))
    if i >= 11: col_num = i - 10

    plt.subplot(1, 10, col_num)
    plt.imshow(Image.open(row['path']))    
    plt.axis('off')
    
plt.tight_layout()
plt.show()

# %% [markdown]
# we can conclude from the first 20 images that have missing values in the `objects_label` column, indicates there is no objects to detect, meaning it didn't gone missing by mistake
# 
# then we are going to fill the missingness with `no_objects`

# %%
data['objects_label'] = data['objects_label'].fillna('no_objects')

# %% [markdown]
# ## EDA

# %% [markdown]
# ### `folder` analysis

# %%
sns.countplot(data=data, y='folder', order=data['folder'].value_counts().index)
plt.title('folders distribution')
plt.show()

# %% [markdown]
# form the folders' images capacity, the user doesn't care about taking personal photos by the phone camera, and rather store images driven from media or friend and the other communities

# %% [markdown]
# ### `caption` and `text` analysis

# %%
def clean_and_analyze_text(text_series, title):
    all_text = ' '.join(text_series.dropna().astype(str))
    
    words = all_text.split()
    english_stopwords = set(stopwords.words('english'))
    words = [word for word in words if word.lower() not in english_stopwords and len(word) > 2]
    word_freq = Counter(words)
    
    # most common words (excluding the first which is often a stopword that slipped through)
    common_words = word_freq.most_common(50)[1:]
    
    fig = make_subplots(rows=1, cols=2, 
                       subplot_titles=(f'Most Common Words in {title}', 
                                     f'Word Cloud for {title}'),
                       column_widths=[0.5, 0.5])
    
    fig.add_trace(
        go.Bar(
            x=[count for _, count in common_words],
            y=[word for word, _ in common_words],
            orientation='h',
            marker_color='skyblue'
        ),
        row=1, col=1
    )
    
    wordcloud = WordCloud(width=800, height=400,
                         background_color='white',
                         font_path='arial').generate(all_text)
    
    # fig.add_layout_image(
    #     dict(
    #         source=wordcloud.to_image(),
    #         xref="x2",
    #         yref="y2",
    #         x=0,
    #         y=1,
    #         sizex=1,
    #         sizey=1,
    #         xanchor="left",
    #         yanchor="top",
    #         sizing="stretch"
    #     ),
    #     row=1, col=2
    # )
    
    # fig.update_layout(
    #     title_text=f"Text Analysis for {title}",
    #     height=600,
    #     width = 1500,
    #     showlegend=False,
    #     xaxis2={'visible': False},
    #     yaxis2={'visible': False},
    #     yaxis={'autorange': "reversed"},
    #     margin=dict(t=100)
    # )
    
    # fig.show()

clean_and_analyze_text(data['caption'], 'caption')
clean_and_analyze_text(data['text'], 'text')

# %% [markdown]
# ![](analysis%20for%20caption.png)
# ![](analysis%20for%20text.png)

# %% [markdown]
# clearly from the word cloud for both of the `text` and `caption`, we can see that:
# 1. repetitive `women` word meaning most images are for a female, and the dominant name in `persons` column is `robin` => so the gallery for a women named `robin`
# 2. we can see she is interested in chess, drawing, also have lots of images in dresses or for dresses, and like reading (specifically for Ken Foullte author, science fiction, art, chess, AI topics), New York Times news, and meals recipes 
# 4. as a career, she has lots of images for python and coding tips maybe, and seems to care about a some kind of class related to her hobbies, and university ads, lots of laptop photog
# 5. as food preference, seems to be mostly related to salad, vegetables, and healthy style routine
# 6. also there are photos for bails, grocery shop bail and other fees type

# %% [markdown]
# ### `background_class` depending on `persons`

# %%
clean_and_analyze_text(data[data['faces_label'] != 'no_person']['background_class'], 'background')

# %% [markdown]
# ![](analysis%20for%20faces%20label%20-%20background%20class.png)

# %% [markdown]
# the gallery owner, usually care to take photos in her house or restaurant, clothing retails store, tobacco store, libraries, and internet or tech related booth

# %% [markdown]
# ### `color_palette` distribution for the `camera` folder

# %%
camera_palettes = data[data['folder'] == 'camera']['color_palette'].apply(ast.literal_eval)

all_colors = [color for palette in camera_palettes for color in palette]

brightness = [0.2126*r + 0.7152*g + 0.0722*b for r,g,b in all_colors]

color_df = pd.DataFrame(all_colors, columns=['R', 'G', 'B'])
color_df['Brightness'] = brightness

print("Brightness Statistics:")
print(color_df['Brightness'].describe())

# 3D Visualization
# fig = plt.figure(figsize=(12, 8))
# ax = fig.add_subplot(111, projection='3d')

# for idx, row in color_df.iterrows():
#     normalized_color = np.array([[row['R']/255, row['G']/255, row['B']/255]])
#     ax.scatter(row['R'], row['G'], row['B'], 
#                c=normalized_color, 
#                s=50, alpha=0.7)

# ax.set_xlabel('Red')
# ax.set_ylabel('Green')
# ax.set_zlabel('Blue')
# ax.set_title('Color Palette in RGB Space (Camera Folder)')

# plt.figure(figsize=(10, 5))
# plt.hist(color_df['Brightness'], bins=20, color='skyblue', edgecolor='black')
# plt.title('Distribution of Color Brightness')
# plt.xlabel('Brightness Value (0-255)')
# plt.ylabel('Frequency')

# plt.tight_layout()
# plt.show()

# print("\nSample Colors with Brightness:")
# print(color_df.head(10))

# %% [markdown]
# ![color palette for camera](color_palette_camera.png)

# %% [markdown]
# we can conclude that most of the gallery owner images have been taken in low light conditions, meaning in evening, then we can say the user becomes active during evening

# %% [markdown]
# ### image pixels features

# %%
data['feature'] = data['feature'].apply(ast.literal_eval)
features = np.array(data['feature'].tolist())

# %%
pca = PCA(n_components=2)
features_2d = pca.fit_transform(features)

df_pca = pd.DataFrame({
    'PC1': features_2d[:, 0],
    'PC2': features_2d[:, 1],
    'Index': data.index,
    'Cluster': data['cluster_id'].astype(str)
})

fig = px.scatter(
    df_pca,
    x='PC1',
    y='PC2',
    color='Cluster',
    color_discrete_sequence=px.colors.qualitative.D3,  # High-contrast palette
    title="2D PCA Projection of Image Feature Vectors",
    hover_name='Index',  # Shows index on hover
    labels={'PC1': 'Principal Component 1', 'PC2': 'Principal Component 2'},
    width=1000,
    height=800
)

fig.update_traces(
    marker=dict(size=5, opacity=0.7, line=dict(width=0.5, color='DarkSlateGrey')),
    selector=dict(mode='markers')
)

fig.show()

# %%
pca = PCA(n_components=3)
features_3d = pca.fit_transform(features)

# Create DataFrame with PCA results and cluster IDs
df_pca = pd.DataFrame({
    'PC1': features_3d[:, 0],
    'PC2': features_3d[:, 1],
    'PC3': features_3d[:, 2],
    'Index': data.index,  # Optional: For hover labels
    'Cluster': data['cluster_id'].astype(str)  # Color points by cluster
})

# Create 3D scatter plot
fig = px.scatter_3d(
    df_pca,
    x='PC1',
    y='PC2',
    z='PC3',
    color='Cluster',  # Points colored by cluster
    color_discrete_sequence=px.colors.qualitative.D3,  # High-contrast palette
    title="3D PCA Projection of Feature Vectors (Colored by Cluster)",
    hover_name='Index',  # Show index on hover
    labels={'PC1': 'Principal Component 1', 'PC2': 'Principal Component 2', 'PC3': 'Principal Component 3'},
    width=1000,
    height=800
)

# Customize marker appearance
fig.update_traces(
    marker=dict(
        size=4,          # Adjust point size
        opacity=0.8,     # Slightly transparent
        line=dict(width=0.2, color='DarkSlateGrey')
    )
)

# Improve layout (optional)
fig.update_layout(
    scene=dict(
        xaxis_title='PC1',
        yaxis_title='PC2',
        zaxis_title='PC3',
    ),
    margin=dict(l=0, r=0, b=0, t=30)  # Adjust margins
)

fig.show()

# %% [markdown]
# we can see that we have a hight dimensional-denise data, and the cluster is interpolated in many places

# %% [markdown]
# ### clusters analysis

# %%
cluster_data = pd.DataFrame()

# %% [markdown]
# #### 1. cluster basic analysis

# %%
cluster_counts = data['cluster_id'].value_counts().reset_index()
cluster_counts.columns = ['cluster_id', 'count']

fig = px.bar(cluster_counts, 
             x='cluster_id', 
             y='count', 
             title='Cluster ID Distribution',
             labels={'cluster_id': 'Cluster ID', 'count': 'Number of Images'})
fig.show()

# Calculate percentages
cluster_dist = data['cluster_id'].value_counts(normalize=True) * 100
print("Percentage distribution across clusters:")
print(cluster_dist.describe())

# %%
print(cluster_counts['count'].describe())
cluster_counts['count'].hist()

cluster_data = cluster_counts.sort_values(by='cluster_id').set_index('cluster_id').reset_index().rename(columns={'count':'total_images', 'cluster_id': 'id'})

bins = [0, 60, 150, float('inf')]
labels = ['low density','moderate density','high density']

cluster_data['cluster_density'] = pd.cut(cluster_data['total_images'], bins=bins, labels=labels)

# %% [markdown]
# we can see there is an outliers, there are clusters that have no more then `1%` of total images, most likely these cluster have repetitive images (duplicate / near duplicate images) that don't have any patterns, we will try to investigate the possibility of merging these clusters

# %%
cluster_dist = data['cluster_id'].value_counts(normalize=True) * 100
mini_cluster = cluster_dist[cluster_dist <= 1].index

print(f"there is {len(mini_cluster)} clusters that have less then 1% from the total images")

# %% [markdown]
# #### 2. relationship between cluster_id and total faces

# %%
print(data['total_faces'].describe())
data['total_faces'].hist()

# %% [markdown]
# there is an outliers

# %%
total_faces_in_clusters = data.groupby('cluster_id')['total_faces'].sum().reset_index()

print(total_faces_in_clusters['total_faces'].describe())
total_faces_in_clusters['total_faces'].hist(bins=30)

# %%
bins = [-1, 0, 50, 200, float('inf')]
labels = ['no faces', 'little faces', 'average faces', 'most faces']

def get_total_faces_per_cluster(cluster_id):
    return total_faces_in_clusters[total_faces_in_clusters['cluster_id'] == cluster_id].total_faces.iloc[0]

cluster_data['total_faces'] = cluster_data['id'].apply(get_total_faces_per_cluster)
cluster_data['faces_categories'] = pd.cut(cluster_data['total_faces'], bins=bins, labels=labels)

# %%
fig = px.bar(total_faces_in_clusters, x='cluster_id', y='total_faces')


fig.update_layout(
    title_text="Cluster Analysis by Face Count",
    height=600,
    width=1000,
    showlegend=False
)

fig.show()


# %%
no_faces_clusters = list(total_faces_in_clusters[total_faces_in_clusters['total_faces'] == 0]['cluster_id'])
most_faces_clusters = list(total_faces_in_clusters[total_faces_in_clusters['total_faces'] >= 200]['cluster_id'])


print(f"no faces clusters: {no_faces_clusters}")
print(f"most faces clusters: {most_faces_clusters}")

# %% [markdown]
# * the clusters `{49, 58, 80}` have most faces
# * and `{2, 4, 10, 12, 14, 19, 20, 23, 24, 26, 27, 28, 29, 31, 34, 35, 36, 38, 39, 40, 41, 42, 44, 45, 48, 51, 52, 53, 55, 56, 60, 62, 65, 66, 68, 69, 70, 71, 72, 74, 75, 76, 78, 79, 82, 83, 86, 88, 89, 90, 91, 93, 94, 95, 96, 97, 99}` have no faces at all

# %% [markdown]
# #### 3. relationship between cluster_id and objects

# %%
def add_comma_prefix(objects_label):
    return "," + objects_label

data['edited_object_label'] = data['objects_label'].apply(add_comma_prefix)
objects_in_cluster = data.groupby('cluster_id')['edited_object_label'].sum().reset_index()
objects_in_cluster



objects_in_cluster['objects_list'] = [set(str(objects_list).split(",")[1:]) for objects_list in objects_in_cluster['edited_object_label']]


# %%
objects = set([object for objects_list in objects_in_cluster['objects_list'] for object in objects_list])

# %%
categories = {
    'Animals': {
        'bear', 'bird', 'cat', 'cow', 'dog', 'elephant', 'giraffe', 
        'horse', 'sheep', 'zebra'
    },
    'Food': {
        'apple', 'banana', 'broccoli', 'cake', 'carrot', 'donut', 
        'hot dog', 'orange', 'pizza', 'sandwich',
        'bottle', 'bowl', 'cup', 'fork', 'knife', 'spoon', 'wine glass', 'vase'
    },
    'Indoor': {
        'bed', 'bench', 'chair', 'couch', 'dining table', 'toilet',
        'clock', 'fire hydrant', 'potted plant', 'scissors', 
        'sink', 'teddy bear', 'toothbrush',
        'oven', 'remote', 'refrigerator', 'tv', 'hair drier', 'toothbrush'
    },
    'Electronics': {
        'cell phone', 'keyboard', 'laptop', 'microwave', 'mouse', 
    },
    'Sports': {
        'baseball bat', 'baseball glove', 'frisbee', 'kite', 
        'skateboard', 'skis', 'snowboard', 'sports ball', 
        'surfboard', 'tennis racket'
    },
    'Personal Items': {
        'backpack', 'handbag', 'suitcase', 'umbrella', 'tie'
    },
    'Outdoor': {
        'parking meter', 'stop sign', 'traffic light',
        'airplane', 'bicycle', 'boat', 'bus', 'car', 'motorcycle', 
        'train', 'truck'
    },
    'Book': {
        'book'
    },
    'People': {
        'person'
    },
    'Miscellaneous': {
        'no_objects'
    }
}

object_to_category = {}

for category, objects in categories.items():
    for obj in objects:
        object_to_category[obj] = category

def map_objects_to_categories(objects_list):
    return [object_to_category.get(obj, 'Unknown') for obj in objects_list]

def get_most_common_category(categories_list):
    return [element[0] for element in Counter(categories_list).most_common(1)][0]

objects_in_cluster['categories_list'] = objects_in_cluster['objects_list'].apply(map_objects_to_categories)
objects_in_cluster['most_common_categories'] = objects_in_cluster['categories_list'].apply(get_most_common_category)

# %%
def get_most_common_category_in_cluster(cluster_id):
    return objects_in_cluster[objects_in_cluster['cluster_id'] == cluster_id]['most_common_categories'].iloc[0]

cluster_data['common_object_label'] = cluster_data['id'].apply(get_most_common_category_in_cluster)

# %% [markdown]
# #### 4. relationship between cluster_id and folder

# %%
fig = px.histogram(data, x='cluster_id', color='folder', 
                   title='Distribution of Folders Across Clusters',
                   labels={'cluster_id': 'Cluster ID', 'folder': 'Folder'},
                   barmode='group',
                  )

fig.update_layout(legend=dict(
    title='Folder',
    yanchor="top",
    y=1,
    xanchor="left",
    x=1.02
))

fig.show()

# %%
def get_dominant_folder(id):
    return Counter(list(data[data['cluster_id'] == id]['folder'])).most_common(1)[0][0]

cluster_data['dominant_folder'] = cluster_data['id'].apply(get_dominant_folder)

# %% [markdown]
# #### 5. relationship between cluster_id and background class

# %%
def add_comma_space_prefix(bg_class):
    if type(bg_class) == str:
        return ", " + bg_class
    return ""

data['edited_background_class'] = data['background_class'].apply(add_comma_space_prefix)
background_class_in_cluster = data.groupby('cluster_id')['edited_background_class'].sum().reset_index()

background_class_in_cluster['backgrounds_list'] = [set(str(background_list).split(", ")[1:]) for background_list in background_class_in_cluster['edited_background_class']]

# %%
backgrounds = set([background for backgrounds_list in background_class_in_cluster['backgrounds_list'] for background in backgrounds_list])

# %%
categories = {
    "Animals": [
        'Alopex lagopus', 'Arctic fox', 'Bonasa umbellus', 'Carduelis carduelis', 
        'Chihuahua', 'Dandie Dinmont', 'Dandie Dinmont terrier', 'Dermochelys coriacea', 
        'Dugong dugon', 'Egretta albus', 'Fringilla montifringilla', 'Great Pyrenees', 
        'Hungarian pointer', 'Indian cobra', 'Naja naja', 'Orcinus orca', 
        'Pan troglodytes', 'Panthera leo', 'Panthera pardus', 'Samoyed', 
        'Samoyede', 'Strix nebulosa', 'Sussex spaniel', 'Syrian egret', 
        'Syrian robin', 'Thalarctos maritimus', 'Turdus migratorius', 'Ursus Maritimus', 
        'Weimaraner', 'West Highland white terrier', 'badger', 'basset', 
        'basset hound', 'brambling', 'carriage dog', 'chickadee', 
        'chimp', 'bittern', 'chimpanzee', 'clumber', 
        'clumber spaniel', 'coach dog', 'crampfish', 'dalmatian', 
        'dugong', 'electric ray', 'gazelle', 'goldfinch', 
        'grampus', 'great gray owl', 'great grey owl', 'great white heron',
        'isopod', 'jellyfish', 'killer', 'killer whale', 
        'king of beasts', 'kuvasz', 'leatherback', 'leatherback turtle', 
        'leathery turtle', 'leopard', 'lion', 'nematode', 
        'nematode worm', 'numbfish', 'orca', 'partridge',
        'peacock', 'polar bear', 'ptarmigan', 'puff',
        'robin', 'roundworm', 'ruffed grouse', 'sea urchin',
        'sea wolf', 'tabby', 'tabby cat', 'titi',
        'titi monkey', 'tusker', 'vizsla', 'whippet',
        'whiptail', 'whiptail lizard', 'white fox', 'zebra'
    ],
    "Clothing & Accessories": [
        'Band Aid', 'T-shirt', 'abaya', 'academic gown', 
        'academic robe', 'apron', 'bandeau', 'bathing cap', 
        'bathing trunks', 'bib', 'bikini', 'blue jean', 
        'bow tie', 'bow-tie', 'bowtie', 'bra', 
        'brassiere', 'breastplate', 'bulletproof vest', 'capitulum', 
        'cardigan', 'cathode-ray oscilloscope', 'gown', 'Windsor tie',
        'cloak', 'clog', 'cowboy boot', 'cowboy hat', 
        'crinoline', 'dark glasses', 'denim', 'diaper', 
        'digital watch', 'doormat', 'dust cover', 'dust jacket', 
        'dust wrapper', 'ear', 'face powder', 'feather boa', 
        'fur coat', 'gas helmet', 'gasmask', 'geta',
        'hair slide', 'handkerchief', 'hankey', 'hankie', 
        'hanky', 'hoopskirt', 'jammies', 'jean', 
        'jersey', 'judge\'s robe', 'kimono', 'knee pad', 
        'lab coat', 'laboratory coat', 'lip rouge', 'lipstick', 
        'maillot', 'mask', 'military uniform', 'miniskirt', 
        'mitten', 'mortarboard', 'mosquito net', 'neck brace', 
        'necklace', 'nappy', 'oxygen mask', 'pajama', 
        'patten', 'pj\'s', 'poke bonnet', 'purse',
        'pyjama', 'running shoe', 'sabot', 'safety pin',
        'sandal', 'sarong', 'scabbard', 'seat belt',
        'seatbelt', 'shades', 'shako', 'shoe shop',
        'shoe store', 'shoe-shop', 'shoji', 'shopping basket',
        'shower cap', 'ski mask', 'sleeping bag', 'smoothing iron',
        'snorkel', 'sock', 'sombrero', 'stole',
        'suit', 'suit of clothes', 'sun blocker', 'sunblock',
        'sunglass', 'sunglasses', 'sunscreen', 'sweatshirt',
        'swimming cap', 'swimming trunks', 'tank suit', 'tee shirt',
        'ten-gallon hat', 'thimble', 'trench coat', 'two-piece',
        'umbrella', 'vestment', 'wig', 'window screen',
        'window shade', 'wine bottle', 'wing'
    ],
    "Food & Drinks": [
        'French loaf', 'Granny Smith', 'artichoke', 'banana', 
        'beer bottle', 'beer glass', 'beigel', 'bell pepper', 
        'bib', 'bagel', 'carbonara', 'cheeseburger', 
        'burrito', 'ananas', 'broccoli', 'cauliflower',
        'chocolate sauce', 'chocolate syrup', 'cocktail shaker', 'coffeepot', 
        'comic book', 'confectionary', 'confectionery', 'consomme', 
        'corn', 'courgette', 'cuke', 'cucumber', 
        'eggnog', 'espresso', 'fig', 'globe artichoke', 
        'guacamole', 'honeycomb', 'hot dog', 'hot pot', 
        'hotdog', 'hotpot', 'ice cream', 'ice lolly', 
        'icecream', 'lollipop', 'lolly', 'meat loaf', 
        'meatloaf', 'orange', 'pear', 'pineapple',
        'pizza', 'pizza pie', 'pop bottle', 'popsicle',
        'potpie', 'pretzel', 'rapeseed', 'red hot',
        'red wine', 'soda bottle', 'soup bowl', 'spaghetti squash',
        'strawberry', 'sweet potato', 'trifle', 'water bottle',
        'water jug', 'zucchini',
        'Crock Pot', 'caldron', 'cauldron', 'cup', 'frying pan', 'frypan',
        'ladle', 'measuring cup', 'mixing bowl', 'plate', 'plate rack',
        'pot', 'salt shaker', 'saltshaker', 'skillet', 'soap dispenser',
        'spatula', 'stove', 'strainer', 'table lamp', 'teapot', 'toaster',
        'waffle iron', 'wooden spoon', 'bakehouse', 'bakery', 'bakeshop',
        'candy store', 'coffeepot', 'dining table', 'fork', 'knife',
        'microwave', 'microwave oven', 'napkin', 'paper towel', 'spoon',
        'toilet paper', 'toilet tissue', 'vase', 'water bottle', 'water jug'
    ],
    "Household Items": [
        'Petri dish', 'abacus', 'ash bin', 'ash-bin', 'ashbin', 'ashcan', 
        'automatic washer', 'bath towel', 'bathroom tissue', 'beaker', 
        'book jacket', 'bookcase', 'bookshop', 'bookstall', 'bookstore', 
        'bottle screw', 'comic book', 'broom', 'bucket', 'buckle', 'cab', 
        'candle', 'carton', 'chest', 'chiffonier', 'cassette', 'cassette player', 
        'chopper', 'cleaver', 'closet', 'coil', 'comfort', 'comforter', 'commode', 
        'conch', 'cot', 'cradle', 'crib', 'crutch', 'day bed', 'desk', 'diaper', 
        'digital clock', 'doormat', 'drum', 'drumstick', 'dumbbell', 'dustbin', 
        'envelope', 'fiddle', 'file', 'file cabinet', 'filing cabinet', 'fire screen', 
        'fireguard', 'flowerpot', 'folding chair', 'footstall', 'forklift', 
        'fountain pen', 'four-poster', 'garbage can', 'grand piano', 'guillotine', 
        'hair drier', 'hair dryer', 'hair spray', 'hammer', 'hamper', 'hand blower', 
        'handbasin', 'handkerchief', 'hankey', 'hankie', 'hanky', 'harmonica', 
        'harp', 'hatchet', 'head', 'helix', 'hook', 'hourglass', 'iron', 
        "jack-o'-lantern", 'jigsaw puzzle', 'joystick', 'keypad', 'kite', 'knot', 
        'lamp shade', 'lampshade', 'lavabo', 'lawn mower', 'letter opener', 
        'library', 'lighthouse', 'lotion', 'loudspeaker', 'loudspeaker system', 
        'loupe', 'mailbag', 'maraca', 'marimba', 'matchstick', 'maypole', 
        'meat cleaver', 'medicine cabinet', 'medicine chest', 'memorial tablet', 
        'menu', 'merry-go-round', 'microphone', 'mike', 'modem', 'monitor', 'mop', 
        'mortar', 'mosquito net', 'mountain tent', 'mouse', 'mouth harp', 
        'mouth organ', 'moving van', 'mower', 'nappy', 'necklace', 'notebook', 
        'notecase', 'obelisk', 'oboe', 'ocarina', 'one-armed bandit', 
        'opera glasses', 'oscilloscope', 'packet', 'paddle', 'pail', 'paintbrush', 
        'pajama', 'paling', 'pandean pipe', 'panpipe', 'paper knife', 'paperknife', 
        'parachute', 'park bench', 'patio', 'pay-phone', 'pay-station', 'pedestal', 
        'pencil eraser', 'perfume', 'photocopier', 'pick', 'pill bottle', 'pillow', 
        'pinwheel', 'plaque', 'plastic bag', 'plectron', 'plectrum', 'plinth', 
        "plumber's helper", 'plunger', 'pocketbook', 'pole', 'pool table', 
        'postbag', 'potter\'s wheel', 'power drill', 'press', 'punch bag', 
        'punchball', 'punching bag', 'punching ball', 'quill', 'quill pen', 
        'quilt', 'radiator', 'remote', 'remote control', 'respirator', 
        'ring-binder', 'rocker', 'rocking chair', 'rotisserie', 'rubber', 
        'rubber eraser', 'scale', 'scooter', 'scope', 'scoreboard', 'screen', 
        'screwdriver', 'sewing machine', 'shield', 'shovel', 'shower curtain', 
        'sliding door', 'slot', 'solar collector', 'solar dish', 'solar furnace', 
        'speaker', 'speaker system', 'speaker unit', 'spider web', "spider's web", 
        'spike', 'spot', 'spotlight', 'stage', 'steel drum', 'stethoscope', 
        'stone wall', 'stop watch', 'stoplight', 'stopwatch', 'street sign', 
        'stretcher', 'studio couch', 'stupa', 'swab', 'swob', 'syringe', 'syrinx', 
        'tam-tam', 'tape player', 'taper', 'teddy', 'teddy bear', 'television', 
        'television system', 'tennis ball', 'terrace', 'thatch', 'thatched roof', 
        'theater curtain', 'theatre curtain', 'throne', 'toilet seat', 'tool kit', 
        'tope', 'torch', 'totem pole', 'toy shop', 'toyshop', 'tray', 'tricycle', 
        'trike', 'trombone', 'tub', 'turnstile', 'typewriter keyboard', 'upright', 
        'upright piano', 'vacuum', 'vacuum cleaner', 'vat', 'vault', 'velvet', 
        'vending machine', 'violin', 'violoncello', 'volute', 'wagon', 'wall clock', 
        'wallet', 'wardrobe', 'wash-hand basin', 'washbasin', 'washbowl', 'washer', 
        'washing machine', 'wastebin', 'wax light', 'weighing machine', 
        'welcome mat', 'whistle', 'whirligig', 'wool', 'woolen', 'woollen', 
        'worm fence', 'wreck', 'wrecker', 'xylophone', 'yurt'
    ],
    "Electronics & Machines": [
        'ATM', 'CD player', 'CRO', 'CRT screen', 
        'automated teller', 'automated teller machine', 'automatic teller', 
        'automatic teller machine', 'blow drier', 'blow dryer', 'cell', 
        'cellphone', 'cellular phone', 'cellular telephone', 'cathode-ray oscilloscope',
        'computer keyboard', 'computer mouse', 'desktop computer', 'digital watch', 
        'entertainment center', 'fixed disk', 'hand-held computer', 
        'hand-held microcomputer', 'hard disc', 'hard disk', 'home theater', 
        'home theatre', 'internet site', 'keypad', 'laptop', 
        'laptop computer', 'modem', 'monitor', 'mouse', 
        'notebook computer', 'oscilloscope', 'radio', 'telephone',
        'photocopier', 'power drill', 'radio reflector', 'radio telescope',
        'remote', 'remote control', 'sewing machine', 'solar collector',
        'solar dish', 'solar furnace', 'space heater', 'tape player',
        'television', 'television system', 'typewriter keyboard', 'vacuum',
        'vacuum cleaner', 'vending machine', 'wireless', 'web site',
        'website'
    ],
    "Vehicles & Transportation": [
        'Model T', 'airliner', 'airship', 'all-terrain bike', 
        'ambulance', 'amphibian', 'amphibious vehicle', 'armored combat vehicle', 
        'armoured combat vehicle', 'army tank', 'articulated lorry', 'assault gun', 
        'bicycle-built-for-two', 'bobsled', 'bobsleigh', 'canoe', 
        'car mirror', 'carriage', 'articulated lorry', 'chopper', 
        'coach', 'container ship', 'container vessel', 'containership', 
        'convertible', 'dirigible', 'dog sled', 'dog sleigh', 
        'dogsled', 'drilling platform', 'forklift', 'gondola',
        'half track', 'limo', 'limousine', 'minibus', 
        'minivan', 'missile', 'mobile home', 'monocycle', 
        'motor scooter', 'mountain bike', 'moving van', 'off-roader', 
        'offshore rig', 'paddy wagon', 'passenger car', 'patrol wagon',
        'police van', 'police wagon', 'race car', 'racer',
        'racing car', 'rig', 'rotisserie', 'roundabout',
        'scooter', 'semi', 'snowmobile', 'snowplough',
        'snowplow', 'streetcar', 'tandem', 'tandem bicycle',
        'tank', 'taxi', 'taxicab', 'tow car',
        'tow truck', 'tractor trailer', 'trailer truck', 'tram',
        'tramcar', 'trolley', 'trolley car', 'trucking rig',
        'unicycle', 'velocipede', 'viaduct', 'wagon'
    ],
    "Musical Instruments": [
        'bassoon', 'banjo', 'acoustic guitar', 'brass', 
        'cello', 'drum', 'flute', 'gong', 
        'grand piano', 'fiddle', 'harmonica', 'harp', 
        'hautbois', 'hautboy', 'maraca', 'marimba', 
        'membranophone', 'microphone', 'mike', 'mouth harp', 
        'mouth organ', 'oboe', 'ocarina', 'pandean pipe', 
        'panpipe', 'steel drum', 'syrinx', 'tam-tam',
        'trombone', 'tympan', 'violin', 'violoncello',
        'xylophone'
    ],
    "Buildings & Structures": [
        'barn', 'boathouse', 'castle', 'Virginia fence', 
        'chainlink fence', 'altar', 'beacon', 'beacon light', 
        'bookshop', 'bookstore', 'candy store', 'church', 
        'church building', 'cinema', 'cliff', 'coast', 
        'coral reef', 'dam', 'dike', 'dock', 
        'dockage', 'docking facility', 'dome', 'drilling platform', 
        'eatery', 'eating house', 'eating place', 'food market', 
        'foreland', 'geyser', 'grocery', 'grocery store',
        'hack', 'headland', 'labyrinth', 'lakeshore', 
        'lakeside', 'library', 'lighthouse', 'megalith', 
        'megalithic structure', 'monastery', 'mosque', 'movie house', 
        'movie theater', 'movie theatre', 'palace', 'patio',
        'pharos', 'picket fence', 'picture palace', 'pier',
        'planetarium', 'plaque', 'prison', 'prison house',
        'promontory', 'restaurant', 'roundabout', 'sand bar',
        'sandbar', 'sea-coast', 'seacoast', 'seashore',
        'site', 'stage', 'steel arch bridge', 'stupa',
        'suspension bridge', 'terrace', 'theater curtain', 'theatre curtain',
        'throne', 'tobacco shop', 'tobacconist', 'tobacconist shop',
        'triumphal arch', 'vale', 'valley', 'viaduct',
        'volcano', 'yurt'
    ],
    "Nature & Plants": [
        'acorn', 'alp', 'ananas', 'artichoke', 
        'banana', 'bell pepper', 'broccoli', 'cauliflower', 
        'Granny Smith', 'chocolate sauce', 'chocolate syrup', 'cliff', 
        'coast', 'coral reef', 'corn', 'courgette', 
        'cucumber', 'cuke', 'daisy', 'fig', 
        'globe artichoke', 'hay', 'head cabbage', 'honeycomb', 
        'mushroom', 'orange', 'pear', 'pineapple',
        'rapeseed', 'sand bar', 'sandbar', 'sea-coast',
        'seacoast', 'seashore', 'sorrel', 'spaghetti squash',
        'spider web', 'spider\'s web', 'strawberry', 'sweet potato',
        'thatch', 'thatched roof', 'volcano', 'zucchini'
    ],
    "Weapons & Armor": [
        'assault rifle', 'aegis', 'buckler', 'breastplate', 
        'bulletproof vest', 'chopper', 'cleaver', 'guillotine',
        'hammer', 'hatchet', 'knife', 'letter opener', 
        'meat cleaver', 'missile', 'paddle', 'sword',
        'pick', 'projectile', 'revolver', 'scabbard',
        'shield', 'six-gun', 'six-shooter', 'spear',
        'torpedo'
    ],
    "Sports & Recreation": [
        'balance beam', 'barbell', 'billiard table', 'bobsled', 
        'bobsleigh', 'bow', 'canoe', 'croquet ball', 
        'crossword', 'crossword puzzle', 'dumbbell', 'golf ball',
        'high bar', 'hockey puck', 'horizontal bar', 'jigsaw puzzle', 
        'kite', 'parallel bars', 'park bench', 'soccer ball',
        'ping-pong ball', 'pool table', 'puck', 'racket',
        'racquet', 'roundabout', 'ski', 'snooker table',
        'tennis ball', 'trampoline', 'volleyball', 'whistle'
    ],
    "Tools & Utensils": [
        'Biro', 'ballpen', 'ballpoint', 'ballpoint pen', 
        'binder', 'binoculars', 'boat paddle', 'bottle screw', 
        'broom', 'bucket', 'candle', 'cassette', 
        'cassette player', 'chain', 'chopper', 'cleaver', 
        'corkscrew', 'crutch', 'cup', 'fountain pen', 
        'frying pan', 'frypan', 'field glasses',
        'hammer', 'hatchet', 'hook', 'iron', 
        'jeweler\'s loupe', 'joystick', 'ladle', 'letter opener', 
        'measuring cup', 'meat cleaver', 'mixing bowl', 'mop', 
        'paddle', 'paintbrush', 'paper knife', 'paperknife', 
        'scissors', 'screwdriver', 'pick', 'pencil eraser',
        'plumber\'s helper', 'plunger', 'potter\'s wheel', 'press',
        'rubber', 'rubber eraser', 'salt shaker', 'saltshaker',
        'scale', 'shovel', 'skillet', 'spatula',
        'strainer', 'swab', 'swob', 'syringe',
        'thimble', 'torch', 'tray', 'wooden spoon'
    ]
}

# First, create the object to category mapping
background_to_category = {}

for category, objects in categories.items():
    for obj in objects:
        background_to_category[obj] = category

# Function to map objects to categories
def map_backgrounds_to_categories(backgrounds_set):
    return [background_to_category.get(obj, 'Unknown') for obj in backgrounds_set]

# Function to get the most common category
def get_most_common_category(categories_list):
    if not categories_list:
        return 'Unknown'
    return Counter(categories_list).most_common(1)[0][0]

# Apply the mapping to your dataframe
background_class_in_cluster['categories_list'] = background_class_in_cluster['backgrounds_list'].apply(map_backgrounds_to_categories)
background_class_in_cluster['most_common_category'] = background_class_in_cluster['categories_list'].apply(get_most_common_category)

# %%
def get_most_common_category_in_cluster(cluster_id):
    return background_class_in_cluster[background_class_in_cluster['cluster_id'] == cluster_id]['most_common_category'].iloc[0]

cluster_data['common_background_class'] = cluster_data['id'].apply(get_most_common_category_in_cluster)

# %% [markdown]
# #### 6. relationship between cluster_id and caption with text

# %%
def clean_and_analyze_text(caption_series, text_series):
    
    all_text = caption_series + text_series
    words = all_text.split()
    
    english_stopwords = set(stopwords.words('english'))
    # Add the words to exclude to the stopwords set
    words_to_exclude = {'front', 'top','whole', 'for','peppa','the', 'group', 'around', 'with', 'person', 'no_text', 'woman', 'man', 'people', 'photography', 'background', 'picture', 'image', 'pictures', 'red', 'white', 'blue', 'black', 'pink'}
    all_stopwords = english_stopwords.union(words_to_exclude)
    
    words = [word.lower() for word in words if word not in all_stopwords and len(word) > 2 and word.lower() != "the" and word.lower() != "for" and not word.endswith('ing')]
    word_freq = Counter(words)
    
    return [word[0] for word in word_freq.most_common(10)]

def get_caption_and_text(cluster_id):
    sub_caption_and_text_in_cluster = caption_and_text_in_cluster[caption_and_text_in_cluster['cluster_id'] == cluster_id]
    return clean_and_analyze_text(sub_caption_and_text_in_cluster['edited_caption'].iloc[0], sub_caption_and_text_in_cluster['edited_text'].iloc[0])


def add_space_prefix(bg_class):
    if type(bg_class) == str:
        return " " + bg_class
    return ""

data['edited_caption'] = data['caption'].apply(add_space_prefix)
data['edited_text'] = data['text'].apply(add_space_prefix)

caption_and_text_in_cluster = data.groupby('cluster_id')[['edited_caption', 'edited_text']].sum().reset_index()

caption_and_text_in_cluster['most_common_text'] = caption_and_text_in_cluster['cluster_id'].apply(get_caption_and_text)



# %%
categories = {
    "Food & Drinks": {
        'chopped','containers', 
        'beans', 'broccoli', 'broccoli,', 'cereal,', 'cheese', 'chicken', 
        'chicken,', 'chocolate', 'coffee', 'corn,', 'cream', 'dinner', 
        'drinks', 'egg', 'eggs,', 'food', 'foods', 'fork', 'fruit', 
        'fruits', 'lunch', 'meal', 'pasta', 'pepper', 'picnic', 'salad', 
        'sauce', 'sliced', 'snack', 'soda', 'sodas', 'soup', 'spoon', 
        'strawberries', 'tea', 'tomatoes', 'tomatoes,', 'watermelon', 'wheat', 
        'wine',  'vegetables',
    },
    "Clothing & Accessories": {
        'bag', 'bracelet', 'bracelets', 'coat', 'denim', 'dress', 'dresses', 
        'glasses', 'hat', 'hat,', 'jacket', 'jeans', 'necklace', 'outfit', 'colored', 'colorful',
        'outfits', 'pants', 'purse', 'purse,', 'sari', 'shirt', 'shoes', 'leather', 'piece', 'pieces','wrist',
        'shoes,', 'skirt', 'sunglasses', 'sunglasses,', 'suit', 'suits', 'sneakers',
        'tie', 'watch', 'watch,', 'watches', 'wedges', 'casual', 'outfit', 'outfits'
    },
    "Nature & Outdoors": {
        'air', 'aurora', 'beach', 'bird', 'branch', 'earth', 'field', 
        'flower', 'flowers', 'galaxy', 'grass', 'green', 'ground', 'hill', 
        'lake', 'lawn', 'lemon', 'light', 'mountain', 'mountains', 'ocean', 
        'owl', 'owls', 'palm', 'plant', 'road', 'rock', 'sand', 'sky', 
        'snow', 'snowy', 'space', 'stars', 'street', 'sunset', 'tree', 
        'trees', 'water', 'waterfall', 'woods', 'yellow'
    },
    "Household Items": {
        'blanket', 'board', 'bowl', 'bowls', 'brush', 
        'calendar', 'candles', 'capsule', 'chair', 'chairs', 'clock', 
        'couch', 'cup', 'desk', 'desk,', 'door', 'drawing', 'fire', 
        'flag', 'flags', 'floor', 'folder', 'glass', 'lamp', 'mirror', 
        'monitor', 'page', 'paint', 'palette', 'pan', 'paper', 'plate',
        'plates', 'pool', 'poster', 'screen', 'skillet', 'slide', 'room'
        'staircase', 'table', 'tables', 'tablespoon', 'wall', 'wooden',
    },
    "Technology & Office": {
        'camera', 'cell', 'code', 'computer', 'data', 'dell', 'education', 'kernel', 'key',
        'language','line','min', 'new', 'next', 'number', 'pair','per', 'public','stock','type', 
        'file', 'git', 'import', 'intelligence', 'keyboard', 'laptop', 'higher', 'notebook', 
        'machine', 'phone', 'photo', 'print', 'python', 'repository', 'international', 
        'school', 'technology', 'university', 'web', 'words', 'logo', 'aly', 'buildings', 'city', 'diploma', 'ean',
    },
    "People & Relationships": {
        'author', 'baby', 'bride', 'children', 'couple', 'crowd', 'face', 
        'friends', 'girl', 'groom', 'hand', 'hands', 'older', 'people', 
        'princess', 'selfie', 'staff', 'women', 'you', 'your'
    },
    "Activities & Events": {
        'art', 'band', 'bar', 'birthday', 'breakfast', 'camp', 'campus', 
        'care', 'chess', 'collage', 'concert', 'cook', 'country', 
        'courtyard', 'daily', 'decorations', 'div', 'drive', 'edit', 
        'evening', 'fashion', 'fitness', 'fireworks', 'game', 'gym', 
        'health', 'healthy', 'hello', 'help', 'history', 'home', 'life', 
        'mental', 'military', 'music', 'news', 'newspaper', 'office', 
        'parade', 'park', 'party', 'plan', 'pose', 'public', 'quote', 
        'read', 'restaurant', 'rit', 'routine', 'row', 'sad', 'series', 
        'shop', 'sidewalk', 'sign', 'snowboarder', 'snowman', 'summer', 
        'theme', 'times', 'total', 'travel', 'tuition', 'variety', 'ken', 
        'version', 'view', 'week', 'workout', 'world', 'year', 'yoga', 
        'york', 'poster', 'book', 'books', 'van', 
    },
    "Sports & Fitness": {
        'barbell', 'dumb', 'fitness', 'gym', 'hard', 'health', 'healthy', 
        'mercurial', 'muscles', 'protein', 'pull', 'reps', 'routine', 
        'row', 'workout', 'yoga'
    },
    "Animals": {
        'bird', 'cat', 'chicken', 'chicken,', 'owl', 'owls', 'pig'
    },
    "Miscellaneous": {
        'add', 'added', 'ago', 'anchor', 'best', 'big', 'bound', 
        'brown', 'bunch',  'circle', 
        'close',  'commit', 
        'covered', 'curls', 'different', 'ess', 'fat', 
        'filled', 'flash', 'four', 'freedom', 'fresh', 'full', 'future', 
        'gold', 'happy', 'hidden',  'image', 
         'large', 'lay', 
        'limit',  'little',  'long', 'look', 'lot', 
        'maroon', 'mat', 'middle', 
         'pearls', 'perched', 
         'plan', 'planet', 'powder', 
        'princess',  'purple', 'raider', 'root', 'secret', 
        'sesame', 'set', 'skin', 'small', 'soft', 'sot', 
         'striped', 'surface', 'sword', 'tall', 'term', 'this', 
        'three', 'tomb', 'tor', 'tower', 'two', 'used', 
        'with', 
    }
}


word_to_category = {}

for category, objects in categories.items():
    for obj in objects:
        word_to_category[obj] = category

def map_words_to_categories(backgrounds_set):
    return [word_to_category.get(obj, 'Unknown') for obj in backgrounds_set]

# Function to get the most common category
def get_most_common_category(categories_list):
    if not categories_list:
        return 'Unknown'
    return Counter(categories_list).most_common(1)[0][0]

# Apply the mapping to your dataframe
caption_and_text_in_cluster['categories_list'] = caption_and_text_in_cluster['most_common_text'].apply(map_words_to_categories)
caption_and_text_in_cluster['most_common_category'] = caption_and_text_in_cluster['categories_list'].apply(get_most_common_category)


# %%
def get_most_common_category_in_cluster(cluster_id):
    return caption_and_text_in_cluster[caption_and_text_in_cluster['cluster_id'] == cluster_id]['most_common_category'].iloc[0]

cluster_data['common_context_theme'] = cluster_data['id'].apply(get_most_common_category_in_cluster)

# %%
cluster_data = cluster_data.drop(columns=["total_faces"])
cluster_data

# %%
cluster_data.drop(columns=['id', 'total_images']).duplicated().sum()

# %%
fig = px.sunburst(
    cluster_data,
    path=['dominant_folder', 'common_context_theme','common_background_class', 'common_object_label', 'id'],
    values='total_images',
    title='Photo Collection Hierarchy',
    width=800,
    height=800
)

# Update layout for better readability
fig.update_layout(
    margin=dict(t=50, l=0, r=0, b=0),
    uniformtext=dict(minsize=10, mode='hide')
)

fig.show()

# %%
len(cluster_data[cluster_data.drop(columns=['id', 'total_images']).duplicated()])

# %% [markdown]
# now we can see that there is `16` duplicate pattern in the clusters, and form the `sunburst` chart we can distinguish:
# 1. from the **`screenshot`** folder we have:
#     * clusters `84, 64, 61, 13, 8, 6, 87, 20` all have the same categories *(Indoor, Clothing & Accessories, Clothing & Accessories)*
#     * clusters `40, 26` all have the same categories *(Indoor, Household Items, Technology & Office)*
#     * clusters `90, 97` all have the same categories *(Indoor, Electronics & Machines, Technology & Office)*
#     * clusters `94, 15, 73` all have the same categories *(Indoor, Household Items, Activities & Events)*
#     * clusters `9, 38` all have the same categories *(Food, Household Items, Activities & Events)*
#     * clusters `42, 37` all have the same categories *(Food, Building & Structure, Activities & Events)*
# 2. from the **`media`** folder we have:
#     * clusters `78, 79, 35, 68, 62, 99` all have the same categories *(Food, Food & Drink, Food & Drink)*
#     * clusters `23, 45, 52, 39, 27` all have the same categories *(Food, Nature & PLants, Food & Drink)*
#     * clusters `10, 66` all have the same categories *(Outdoor, Building & Structure, Miscellaneous)*
#     * clusters `48, 57` all have the same categories *(Indoor, Household Items, Household Items)*
# 3. from the **`myPhoto`** folder we have:
#     * clusters `33, 55, 75, 86` all have the same categories *(Food, Household Items, Activities & Events)*
#     * clusters `1, 83` all have the same categories *(Indoor, Household Items, Activities & Events)*
#     * clusters `88, 50, 43` all have the same categories *(Indoor, Clothing & Accessories, Activities & Events)*
# 4. from the **`camera`** folder we have:
#     * clusters `80, 49` all have the same categories *(Food, Clothing & Accessories, Activities & Events)*
#     * clusters `17, 58` all have the same categories *(Indoor, Clothing & Accessories, Activities & Events)*

# %% [markdown]
# ### Duplicate Cluster Patterns (16 Total)
# 
# | Folder         | Clusters                     | Categories (context_theme `→` background_class `→` object_label)               |
# |----------------|-----------------------------|-------------------------------------------------------|
# | **Screenshot** | 84, 64, 61, 13, 8, 6, 87, 20 | Indoor `→` Clothing & Accessories `→` Clothing & Accessories |
# |                | 40, 26                      | Indoor `→` Household Items `→` Technology & Office          |
# |                | 90, 97                      | Indoor `→` Electronics & Machines `→` Technology & Office   |
# |                | 94, 15, 73                  | Indoor `→` Household Items `→` Activities & Events         |
# |                | 9, 38                       | Food `→` Household Items `→` Activities & Events           |
# |                | 42, 37                      | Food `→` Building & Structure `→` Activities & Events      |
# | **Media**      | 78, 79, 35, 68, 62, 99      | Food `→` Food & Drink `→` Food & Drink                     |
# |                | 23, 45, 52, 39, 27          | Food `→` Nature & Plants `→` Food & Drink                  |
# |                | 10, 66                      | Outdoor `→` Building & Structure `→` Miscellaneous         |
# |                | 48, 57                      | Indoor `→` Household Items `→` Household Items             |
# |                | 33, 55, 75, 86              | Food `→` Household Items `→` Activities & Events           |
# |                | 1, 83                       | Indoor `→` Household Items `→` Activities & Events         |
# |                | 88, 50, 43                  | Indoor `→` Clothing & Accessories `→` Activities & Events  |
# | **Camera**     | 80, 49                      | Food `→` Clothing & Accessories `→` Activities & Events    |
# |                | 17, 58                      | Indoor `→` Clothing & Accessories `→` Activities & Events  |

# %%
def create_cluster_mapping(cluster_data):
    # Define the duplicate groups from your analysis
    duplicate_groups = [
        # Screenshot folder groups
        [84, 64, 61, 13, 8, 6, 87, 20],
        [40, 26],
        [90, 97],
        [94, 15, 73],
        [9, 38],
        [42, 37],
        
        # Media folder groups
        [78, 79, 35, 68, 62, 99],
        [23, 45, 52, 39, 27],
        [10, 66],
        [48, 57],
        # MyPhoto folder groups
        [33, 55, 75, 86],
        [1, 83],
        [88, 50, 43],
        
        # Camera folder groups
        [80, 49],
        [17, 58]
    ]
    
    # Create mapping dictionary
    cluster_map = {}
    letter_idx = 0
    
    # First map all duplicate groups
    for group in duplicate_groups:
        letter = string.ascii_uppercase[letter_idx]
        for cluster_id in group:
            cluster_map[cluster_id] = letter
        letter_idx += 1
    
    # Then map remaining unique clusters (not in any duplicate group)
    all_duplicates = {id for group in duplicate_groups for id in group}
    
    for cluster_id in cluster_data['id'].unique():
        if cluster_id not in cluster_map and cluster_id not in all_duplicates:
            # Skip -1 (noise cluster) if present
            if cluster_id == -1:
                cluster_map[cluster_id] = "Noise"
            elif letter_idx < 26:  # Only use A-Z
                cluster_map[cluster_id] = string.ascii_uppercase[letter_idx]
                letter_idx += 1
            else:
                cluster_map[cluster_id] = f"Z{letter_idx-25}"  # Continue with Z1, Z2 etc.
    
    return cluster_map

# Example usage:
cluster_mapping = create_cluster_mapping(cluster_data)

# To add the mapping to your DataFrame:
cluster_data['cluster_group'] = cluster_data['id'].map(cluster_mapping)
cluster_data

# %%
len(cluster_data['cluster_group'].unique())

# %% [markdown]
# we reduce the clusters from `101` to `28`

# %%
data = data.drop(columns=['edited_text', 'edited_caption', 'edited_background_class', 'edited_object_label'])

# %%
data = data.merge(cluster_data.drop(columns=['total_images']), left_on='cluster_id', right_on='id', how='inner').drop(columns=['id'])

# %%
pca = PCA(n_components=2)
features_2d = pca.fit_transform(features)

df_pca = pd.DataFrame({
    'PC1': features_2d[:, 0],
    'PC2': features_2d[:, 1],
    'Index': data.index,
    'Cluster': data['cluster_group'].astype(str)
})

fig = px.scatter(
    df_pca,
    x='PC1',
    y='PC2',
    color='Cluster',
    color_discrete_sequence=px.colors.qualitative.D3,
    title="2D PCA Projection of Image Feature Vectors",
    hover_name='Index',
    labels={'PC1': 'Principal Component 1', 'PC2': 'Principal Component 2'},
    width=1000,
    height=800
)

fig.update_traces(
    marker=dict(size=5, opacity=0.7, line=dict(width=0.5, color='DarkSlateGrey')),
    selector=dict(mode='markers')
)

fig.show()

# %%
pca = PCA(n_components=3)
features_3d = pca.fit_transform(features)
df_pca = pd.DataFrame({
    'PC1': features_3d[:, 0],
    'PC2': features_3d[:, 1],
    'PC3': features_3d[:, 2],
    'Index': data.index,
    'Cluster': data['cluster_group'].astype(str)
})
fig = px.scatter_3d(
    df_pca,
    x='PC1',
    y='PC2',
    z='PC3',
    color='Cluster',
    color_discrete_sequence=px.colors.qualitative.D3,
    title="3D PCA Projection of Feature Vectors (Colored by Cluster)",
    hover_name='Index',
    labels={'PC1': 'Principal Component 1', 'PC2': 'Principal Component 2', 'PC3': 'Principal Component 3'},
    width=1000,
    height=800
)
fig.update_traces(
    marker=dict(
        size=4,        
        opacity=0.8,   
        line=dict(width=0.2, color='DarkSlateGrey')
    )
)
fig.update_layout(
    scene=dict(
        xaxis_title='PC1',
        yaxis_title='PC2',
        zaxis_title='PC3',
    ),
    margin=dict(l=0, r=0, b=0, t=30)
)

fig.show()

# %% [markdown]
# ### total images per `month` and `day`

# %%

data['date'] = pd.to_datetime(data['date'])
data['month'] = data['date'].dt.month
data['month_name'] = data['date'].dt.month_name()

month_order = ['January', 'February', 'March', 'April', 'May', 'June', 
               'July', 'August', 'September', 'October', 'November', 'December']
data['month_name'] = pd.Categorical(data['month_name'], categories=month_order, ordered=True)

month_counts = data['month_name'].value_counts().sort_index()

fig = px.bar(
    x=month_counts.index,
    y=month_counts.values,
)

fig.update_xaxes(title_text="Month")
fig.update_yaxes(title_text="Total Images")

fig.show()

# %% [markdown]
# we can conclude that during December and summer the user took more images then the rest of seasons

# %%
data['date'] = pd.to_datetime(data['date'])
data['day'] = data['date'].dt.date

day_counts = data['day'].value_counts().sort_index()

fig = px.bar(
    x=day_counts.index,
    y=day_counts.values,
)

fig.update_xaxes(title_text="Month")
fig.update_yaxes(title_text="Total Images")

fig.show()


# %%
data['day'] = pd.to_datetime(data['day'])
Nov_25_2024 = data[data['day'] == pd.to_datetime("2024-11-25")]

all_text = (' '.join(Nov_25_2024['caption'].dropna().astype(str)) 
            + ' '.join(Nov_25_2024['text'].dropna().astype(str)) 
            + ' '.join([obj for obj_list in list(Nov_25_2024['objects_label'].dropna()) for obj in obj_list.split(",")])
            + ' '.join([bg for bg_list in list(Nov_25_2024['background_class'].dropna()) for bg in bg_list.split(", ")]))

words = all_text.split()
english_stopwords = set(stopwords.words('english'))
words = [word for word in words if word.lower() not in english_stopwords and len(word) > 2]
word_freq = Counter(words)

# most common words (excluding the first which is often a stopword that slipped through)
common_words = word_freq.most_common(50)[1:]

fig = make_subplots(rows=1, cols=2, 
                   subplot_titles=(f'Most Common Words in Nov 25, 2024 images', 
                                 f'Word Cloud for Nov 25, 2024 images'),
                   column_widths=[0.5, 0.5])

fig.add_trace(
    go.Bar(
        x=[count for _, count in common_words],
        y=[word for word, _ in common_words],
        orientation='h',
        marker_color='skyblue'
    ),
    row=1, col=1
)

wordcloud = WordCloud(width=800, height=400,
                     background_color='white',
                     font_path='arial').generate(all_text)

# fig.add_layout_image(
#     dict(source=wordcloud.to_image(), xref="x2", yref="y2", x=0, y=1, sizex=1, sizey=1, xanchor="left", yanchor="top", sizing="stretch"), row=1, col=2)

# fig.update_layout(title_text=f"Text Analysis for Nov 25, 2024 images", height=600, width = 1500, showlegend=False, xaxis2={'visible': False}, yaxis2={'visible': False}, yaxis={'autorange': "reversed"}, margin=dict(t=100))

# fig.show()


# %% [markdown]
# ![](nov_25_2024_image.png)
# 
# clearly the owner gallery have her birthday in **`Nov 25`**

# %%
data['day'] = pd.to_datetime(data['day'])
Nov_25_2024 = data[data['day'].isin([pd.to_datetime("2024-12-8"), 
                                    pd.to_datetime("2024-12-10"), 
                                   ])]

all_text = (' '.join(Nov_25_2024['caption'].dropna().astype(str)) 
            + ' '.join([obj for obj_list in list(Nov_25_2024['objects_label'].dropna()) for obj in obj_list.split(",")])
            + ' '.join([bg for bg_list in list(Nov_25_2024['background_class'].dropna()) for bg in bg_list.split(", ")]))

words = all_text.split()
english_stopwords = set(stopwords.words('english'))
words = [word for word in words if word.lower() not in english_stopwords and len(word) > 2]
word_freq = Counter(words)

# most common words (excluding the first which is often a stopword that slipped through)
common_words = word_freq.most_common(50)[1:]

fig = make_subplots(rows=1, cols=2, 
                   subplot_titles=(f'Most Common Words in Dec 8, 2024 images', 
                                 f'Word Cloud for Dec 8, 2024 images'),
                   column_widths=[0.5, 0.5])

fig.add_trace(
    go.Bar(
        x=[count for _, count in common_words],
        y=[word for word, _ in common_words],
        orientation='h',
        marker_color='skyblue'
    ),
    row=1, col=1
)

wordcloud = WordCloud(width=800, height=400,
                     background_color='white',
                     font_path='arial').generate(all_text)

# fig.add_layout_image(
#     dict(source=wordcloud.to_image(), xref="x2", yref="y2", x=0, y=1, sizex=1, sizey=1, xanchor="left", yanchor="top", sizing="stretch"), row=1, col=2)

# fig.update_layout(title_text=f"Text Analysis for Dec 8, 2024 images", height=600, width = 1500, showlegend=False, xaxis2={'visible': False}, yaxis2={'visible': False}, yaxis={'autorange': "reversed"}, margin=dict(t=100))

# fig.show()


# %% [markdown]
# ![](dec8.png)
# 
# **`Dec 8`**, it is the freedom of Syria 

# %% [markdown]
# ### features correlation

# %%
print(data.columns)
data.dtypes

# %%
new_data = data.drop(columns=['feature', 'color_palette', 'path'])

numerical_features = new_data.select_dtypes(include=['float64', 'int64']).columns
categorical_features = new_data.select_dtypes(include=['object', 'category']).columns

def cramers_v(x, y):
    confusion_matrix = pd.crosstab(x, y)
    chi2 = stats.chi2_contingency(confusion_matrix)[0]
    n = confusion_matrix.sum().sum()
    phi2 = chi2/n
    r, k = confusion_matrix.shape
    return np.sqrt(phi2 / min((k-1), (r-1)))


cramer_matrix = pd.DataFrame(index=categorical_features,
                           columns=categorical_features)

for col1 in categorical_features:
    for col2 in categorical_features:
        cramer_matrix.loc[col1, col2] = cramers_v(new_data[col1], new_data[col2])

# plt.figure(figsize=(10, 6))
# sns.heatmap(cramer_matrix.astype(float), annot=True, cmap='Blues', fmt=".2f")
# plt.title("Cramér's V Correlation Between Categorical Features")
# plt.show()

# corr_matrix = new_data[numerical_features].corr()

# plt.figure(figsize=(10, 6))
# sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f")
# plt.title("Feature Correlation Matrix")
# plt.show()

# %% [markdown]
# ![](correlation%20cat.png)
# ![](correlation%20num.png)

# %% [markdown]
# high correlation between categorical features

# %% [markdown]
# ## Preprocessing

# %% [markdown]
# ### create new features and preprocess
# 
# **new features:**
# 1. color brightness
# 2. color variance
# 3. color intensity
# 4. has person

# %%
def get_total_object_per_image(total_objects_list):
    return sum(total_objects_list)

def preprocess_data(data):
    data = data.drop(columns=['month_name', 'path'])
    
    data['caption'] = data['caption'].str.lower()
    data['text'] = data['text'].str.lower()
    
    data['date'] = pd.to_datetime(data['date'])
    data['day'] = data['date'].dt.day
    
    def process_color_palette(palette):
        try:
            colors = literal_eval(palette) if isinstance(palette, str) else palette
            if len(colors) > 0:
                avg_r = np.mean([c[0] for c in colors])
                avg_g = np.mean([c[1] for c in colors])
                avg_b = np.mean([c[2] for c in colors])
                return [avg_r, avg_g, avg_b]
            return [0, 0, 0]
        except:
            return [0, 0, 0]
    
    color_cols = ['avg_r', 'avg_g', 'avg_b']
    data[color_cols] = pd.DataFrame(data['color_palette'].apply(process_color_palette).tolist(), index=data.index)
    
    data['color_intensity'] = (data['avg_r'] + data['avg_g'] + data['avg_b']) / 3
    data['color_variance'] = data[['avg_r', 'avg_g', 'avg_b']].std(axis=1)
    data['color_brightness'] = 0.2126*data['avg_r'] + 0.7152*data['avg_g'] + 0.0722*data['avg_b']
    
    data['feature'] = data['feature'].apply(lambda x: literal_eval(x) if isinstance(x, str) else x)
    
    data['has_person'] = data['caption'].str.contains('person|people|man|woman', case=False, regex=True).fillna(0).astype(int)
    data['has_person'] =  data['objects_label'].str.contains('person', case=False, regex=True).fillna(0).astype(int)
    
    data['total_objects'] = data['total_objects'].apply(ast.literal_eval)

    data['total_object_int'] = data['total_objects'].apply(get_total_object_per_image)
    
    
    data = data.drop(columns=['color_palette', 'avg_r', 'avg_g', 'avg_b', 'date', 'total_objects'])
    
    return data

preprocessed_data = preprocess_data(data)

# %% [markdown]
# ### correlation with clusters groups

# %%

def cramers_v(x, y):
    """Calculate Cramér's V statistic for categorical-categorical association"""
    confusion_matrix = pd.crosstab(x, y)
    chi2 = chi2_contingency(confusion_matrix)[0]
    n = confusion_matrix.sum().sum()
    phi2 = chi2 / n
    r, k = confusion_matrix.shape
    return np.sqrt(phi2 / min((k-1), (r-1)))

def correlation_with_cluster(preprocessed_data):
    results = []
    
    # Encode cluster_group for numerical correlations
    le = LabelEncoder()
    encoded_cluster = le.fit_transform(preprocessed_data['cluster_group'])
    
    for column in preprocessed_data.columns:
        if column == 'cluster_group':
            continue
            
        # Categorical features
        if preprocessed_data[column].dtype in ['object', 'category']:
            try:
                # Skip text columns
                if column in ['caption', 'text', 'objects_label', 'background_class', 'feature']:
                    continue
                    
                # Calculate Cramer's V
                v = cramers_v(preprocessed_data[column], preprocessed_data['cluster_group'])
                results.append({
                    'feature': column,
                    'correlation_type': 'Cramer\'s V',
                    'value': v,
                    'interpretation': 'categorical'
                })
            except:
                continue
                
        # Numerical features
        elif preprocessed_data[column].dtype in ['int64', 'float64', 'int32']:
            # Group by cluster and prepare for ANOVA
            grouped_data = [preprocessed_data[column][preprocessed_data['cluster_group'] == group] 
                          for group in preprocessed_data['cluster_group'].unique()]
            
            # Calculate ANOVA F-statistic
            f_stat, p_value = f_oneway(*grouped_data)
            eta_squared = f_stat / (f_stat + (len(preprocessed_data) - len(grouped_data)))
            
            results.append({
                'feature': column,
                'correlation_type': 'ANOVA Eta-squared',
                'value': eta_squared,
                'interpretation': 'numerical'
            })
    
    return pd.DataFrame(results).sort_values('value', ascending=False)

# Run the analysis
correlation_results = correlation_with_cluster(preprocessed_data)
correlation_results

# %%
training_data= preprocessed_data.drop(columns=['cluster_id', 'has_person', 'total_faces', 'color_brightness', 'total_object_int', 'color_intensity', 'month','color_variance', 'day'])

# %%
print(type(training_data['feature'].iloc[0]))


# %% [markdown]
# ### prepare the training and testing data

# %%
# افترضنا أن training_data موجود مسبقًا وهو نسخة من preprocessed_data

# استخراج embeddings كمصفوفة 2D من العمود 'feature'
feature_embeddings = np.vstack(training_data['feature'].values)

# إزالة الأعمدة غير المستخدمة من X (بما فيها 'feature' و 'cluster_group')
X = training_data.drop(columns=['cluster_group', 'feature'])

# تحويل X إلى numpy array (لو كان يحتوي فقط على أعداد) أو معالجته قبل الدمج
# هنا نحتاج نتأكد من أن كل الأعمدة عددية، وإلا عليك ترميزها أولًا
# مثلاً، لتحويل الأعمدة النصية/التصنيفية إلى أرقام، يمكن استخدام LabelEncoder أو OneHotEncoder

# مثال: ترميز بعض الأعمدة التصنيفية (لو هناك أعمدة نصية)

X_encoded = X.copy()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns

for col in categorical_cols:
    le = LabelEncoder()
    X_encoded[col] = le.fit_transform(X[col].astype(str))

# الآن نحول X_encoded إلى numpy array
X_array = X_encoded.values

# دمج embeddings مع X_array (عموديًا)
X_final = np.hstack((X_array, feature_embeddings))

# y كما هو
y = training_data['cluster_group']

# تقسيم البيانات إلى train و test
X_train, X_test, y_train, y_test = train_test_split(
    X_final, y,
    test_size=0.2,
    random_state=42,
    shuffle=True
)


# %%
# نفترض أن training_data موجود مسبقًا وأن feature_embeddings جاهز

# فصل الميزات النصية والتصنيفية
text_features = ['caption', 'faces_label', 'objects_label', 'text', 'background_class']
categorical_features = ['folder', 'cluster_density', 'faces_categories',
                        'common_object_label', 'dominant_folder', 
                        'common_background_class', 'common_context_theme']

# فصل X و y
X = training_data.drop(columns=['cluster_group', 'feature'])
y = training_data['cluster_group']

# تقسيم البيانات مع التأكد أن X و y DataFrame و Series
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    shuffle=True
)

# حساب مواقع الصفوف بعد إعادة التهيئة (reset_index)
train_pos_idx = X_train.reset_index(drop=True).index.values
test_pos_idx = X_test.reset_index(drop=True).index.values

# تجهيز المحول للنصوص
text_transformer = TfidfVectorizer(max_features=100, stop_words='english')
X_train_text = text_transformer.fit_transform(X_train[text_features].apply(lambda x: ' '.join(x.astype(str)), axis=1))

# تجهيز المحول للميزات التصنيفية
cat_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])
X_train_cat = cat_transformer.fit_transform(X_train[categorical_features])

# دمج الميزات النصية والتصنيفية في مصفوفة واحدة
X_train_processed = np.hstack([
    X_train_text.toarray(),
    X_train_cat,
])

# دمج مع ميزات التضمين (feature embeddings)
X_train_final = np.hstack([
    X_train_processed,
    feature_embeddings[train_pos_idx]
])

# تجهيز بيانات الاختبار بنفس المحولات
X_test_text = text_transformer.transform(X_test[text_features].apply(lambda x: ' '.join(x.astype(str)), axis=1))
X_test_cat = cat_transformer.transform(X_test[categorical_features])

X_test_processed = np.hstack([
    X_test_text.toarray(),
    X_test_cat,
])

X_test_final = np.hstack([
    X_test_processed,
    feature_embeddings[test_pos_idx]
])

# y تبقى كما هي (فئات)، لا تحتاج إلى تحويل onehot
y_train_final = y_train.values
y_test_final = y_test.values

print("Shapes after processing:")
print(f"X_train_final: {X_train_final.shape}")
print(f"X_test_final: {X_test_final.shape}")
print(f"y_train_final: {y_train_final.shape}")
print(f"y_test_final: {y_test_final.shape}")


# %% [markdown]
# ## ML

# %%
models = {
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000, multi_class='multinomial', random_state=42),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
    "LightGBM": LGBMClassifier(random_state=42),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42),
}


# %%
results = {}

for name, model in models.items():
    print(f"\n=== Training {name} ===")
    start_time = time.time()
    
    model.fit(X_train_final, y_train)
    y_pred = model.predict(X_test_final)
    
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    cv_scores = cross_val_score(model, X_train_final, y_train, cv=5, scoring='accuracy')
    train_time = time.time() - start_time
    
    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1 Score (weighted): {f1:.4f}")
    print(f"CV Accuracy Mean: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    print(f"Training Time: {train_time:.2f} seconds")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    results[name] = {
        'accuracy': accuracy,
        'f1_score': f1,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'training_time': train_time,
        'classification_report': classification_report(y_test, y_pred, output_dict=True)
    }


# %%
results_df = pd.DataFrame({
    model_name: {
        'Accuracy': metrics['accuracy'],
        'F1 Score': metrics['f1_score'],
        'CV Mean Accuracy': metrics['cv_mean'],
        'CV Std': metrics['cv_std'],
        'Training Time (s)': metrics['training_time']
    } for model_name, metrics in results.items()
}).T

print("\nSummary of results:")
print(results_df)


# %%
# Comparison table
comparison = pd.DataFrame.from_dict(results, orient='index')
print(comparison[['accuracy', 'f1_score', 'cv_mean', 'training_time']].sort_values('accuracy', ascending=False))

# Detailed reports
for name, res in results.items():
    print(f"\n==== {name} Classification Report ====")
    print(res['report'])

# %%
print(data.columns.tolist())


# %% [markdown]
# 

# %% [markdown]
# 

# %%
print("=== Training Random Forest ===")
start_time = time.time()

rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train_final, y_train)
rf_pred = rf_model.predict(X_test_final)

rf_accuracy = accuracy_score(y_test, rf_pred)
rf_f1 = f1_score(y_test, rf_pred, average='weighted')
rf_cv_scores = cross_val_score(rf_model, X_train_final, y_train, cv=5, scoring='accuracy')
rf_train_time = time.time() - start_time

print(f"Accuracy: {rf_accuracy:.4f}")
print(f"F1 Score (weighted): {rf_f1:.4f}")
print(f"CV Accuracy Mean: {rf_cv_scores.mean():.4f} (+/- {rf_cv_scores.std():.4f})")
print(f"Training Time: {rf_train_time:.2f} seconds")
print("\nClassification Report:")
print(classification_report(y_test, rf_pred))


# %%
print("=== Training Logistic Regression ===")
start_time = time.time()

lr_model = LogisticRegression(max_iter=1000, multi_class='multinomial', random_state=42)
lr_model.fit(X_train_final, y_train)
lr_pred = lr_model.predict(X_test_final)

lr_accuracy = accuracy_score(y_test, lr_pred)
lr_f1 = f1_score(y_test, lr_pred, average='weighted')
lr_cv_scores = cross_val_score(lr_model, X_train_final, y_train, cv=5, scoring='accuracy')
lr_train_time = time.time() - start_time

print(f"Accuracy: {lr_accuracy:.4f}")
print(f"F1 Score (weighted): {lr_f1:.4f}")
print(f"CV Accuracy Mean: {lr_cv_scores.mean():.4f} (+/- {lr_cv_scores.std():.4f})")
print(f"Training Time: {lr_train_time:.2f} seconds")
print("\nClassification Report:")
print(classification_report(y_test, lr_pred))


# %%
print("=== Training K-Nearest Neighbors ===")
start_time = time.time()

knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(X_train_final, y_train)
knn_pred = knn_model.predict(X_test_final)

knn_accuracy = accuracy_score(y_test, knn_pred)
knn_f1 = f1_score(y_test, knn_pred, average='weighted')
knn_cv_scores = cross_val_score(knn_model, X_train_final, y_train, cv=5, scoring='accuracy')
knn_train_time = time.time() - start_time

print(f"Accuracy: {knn_accuracy:.4f}")
print(f"F1 Score (weighted): {knn_f1:.4f}")
print(f"CV Accuracy Mean: {knn_cv_scores.mean():.4f} (+/- {knn_cv_scores.std():.4f})")
print(f"Training Time: {knn_train_time:.2f} seconds")
print("\nClassification Report:")
print(classification_report(y_test, knn_pred))


# %%
print("=== Training LightGBM ===")
start_time = time.time()

lgb_model = LGBMClassifier(random_state=42)
lgb_model.fit(X_train_final, y_train)
lgb_pred = lgb_model.predict(X_test_final)

lgb_accuracy = accuracy_score(y_test, lgb_pred)
lgb_f1 = f1_score(y_test, lgb_pred, average='weighted')
lgb_cv_scores = cross_val_score(lgb_model, X_train_final, y_train, cv=5, scoring='accuracy')
lgb_train_time = time.time() - start_time

print(f"Accuracy: {lgb_accuracy:.4f}")
print(f"F1 Score (weighted): {lgb_f1:.4f}")
print(f"CV Accuracy Mean: {lgb_cv_scores.mean():.4f} (+/- {lgb_cv_scores.std():.4f})")
print(f"Training Time: {lgb_train_time:.2f} seconds")
print("\nClassification Report:")
print(classification_report(y_test, lgb_pred))


# %%

# ترميز التسميات النصية إلى أرقام
le = LabelEncoder()
y_train_encoded = le.fit_transform(y_train)
y_test_encoded = le.transform(y_test)

# تدريب نموذج XGBoost
print("=== Training XGBoost ===")
start_time = time.time()

xgb_model = XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42)
xgb_model.fit(X_train_final, y_train_encoded)
xgb_pred_encoded = xgb_model.predict(X_test_final)

# حساب المقاييس
xgb_accuracy = accuracy_score(y_test_encoded, xgb_pred_encoded)
xgb_f1 = f1_score(y_test_encoded, xgb_pred_encoded, average='weighted')
xgb_cv_scores = cross_val_score(xgb_model, X_train_final, y_train_encoded, cv=5, scoring='accuracy')
xgb_train_time = time.time() - start_time

# طباعة النتائج
print(f"Accuracy: {xgb_accuracy:.4f}")
print(f"F1 Score (weighted): {xgb_f1:.4f}")
print(f"CV Accuracy Mean: {xgb_cv_scores.mean():.4f} (+/- {xgb_cv_scores.std():.4f})")
print(f"Training Time: {xgb_train_time:.2f} seconds")

# طباعة التقرير باستخدام التسميات الأصلية
xgb_pred_labels = le.inverse_transform(xgb_pred_encoded)
y_test_labels = le.inverse_transform(y_test_encoded)

print("\nClassification Report:")
print(classification_report(y_test_labels, xgb_pred_labels))


# %% [markdown]
# ML

# %%
# ========= إعداد البيانات =========

# 1. تقسيم البيانات إلى train_val و test (80% و 20%)
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=True
)

# 2. تقسيم train_val إلى train و validation (80% و 20%)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=0.2, random_state=42, shuffle=True
)

# 3. إعداد المؤشرات للربط مع feature_embeddings
train_pos_idx = X_train.reset_index(drop=True).index.values
val_pos_idx = X_val.reset_index(drop=True).index.values
test_pos_idx = X_test.reset_index(drop=True).index.values

# 4. معالجة النصوص (TF-IDF)
text_transformer = TfidfVectorizer(max_features=100, stop_words='english')
X_train_text = text_transformer.fit_transform(X_train[text_features].apply(lambda x: ' '.join(x.astype(str)), axis=1))
X_val_text = text_transformer.transform(X_val[text_features].apply(lambda x: ' '.join(x.astype(str)), axis=1))
X_test_text = text_transformer.transform(X_test[text_features].apply(lambda x: ' '.join(x.astype(str)), axis=1))

# 5. معالجة الميزات التصنيفية (تعويض + OneHot)
cat_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])
X_train_cat = cat_transformer.fit_transform(X_train[categorical_features])
X_val_cat = cat_transformer.transform(X_val[categorical_features])
X_test_cat = cat_transformer.transform(X_test[categorical_features])

# 6. دمج النصوص والميزات التصنيفية
X_train_processed = np.hstack([X_train_text.toarray(), X_train_cat])
X_val_processed = np.hstack([X_val_text.toarray(), X_val_cat])
X_test_processed = np.hstack([X_test_text.toarray(), X_test_cat])

# 7. إضافة التمثيلات العددية (feature_embeddings)
X_train_final = np.hstack([X_train_processed, feature_embeddings[train_pos_idx]])
X_val_final = np.hstack([X_val_processed, feature_embeddings[val_pos_idx]])
X_test_final = np.hstack([X_test_processed, feature_embeddings[test_pos_idx]])

# 8. ترميز التسميات
le = LabelEncoder()
y_train_final = le.fit_transform(y_train)
y_val_final = le.transform(y_val)
y_test_final = le.transform(y_test)

# %%
# ===== دالة الهدف لـ Optuna =====
def objective_rf(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 1000, step=100),
        'max_depth': trial.suggest_int('max_depth', 5, 50),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
        'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 20),
        'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2', None]),
        'bootstrap': trial.suggest_categorical('bootstrap', [True, False]),
        'random_state': 42,
        'n_jobs': -1
    }
    model = RandomForestClassifier(**params)
    model.fit(X_train_final, y_train_final)
    preds = model.predict(X_val_final)  # X_val_final, y_val_final: بيانات التحقق
    f1 = f1_score(y_val_final, preds, average='weighted')
    return f1

print("=== Starting Optuna Hyperparameter Tuning ===")
start_time = time.time()

# تأكد من تعريف X_val_final و y_val_final بنفس طريقة تجهيز X_train_final (نفس التحويلات)
study_rf = optuna.create_study(direction='maximize')
study_rf.optimize(objective_rf, n_trials=50)

print("✅ Best RF F1 Score:", study_rf.best_value)
print("✅ Best RF Parameters:", study_rf.best_trial.params)

# ===== تدريب النموذج النهائي باستخدام أفضل المعاملات =====
print("\n=== Training Final Random Forest with Best Params ===")

best_params = study_rf.best_trial.params
best_params['random_state'] = 42
best_params['n_jobs'] = -1

rf_model = RandomForestClassifier(**best_params)
rf_model.fit(X_train_final, y_train_final)

# تقييم على مجموعة الاختبار
rf_pred = rf_model.predict(X_test_final)

rf_accuracy = accuracy_score(y_test_final, rf_pred)
rf_f1 = f1_score(y_test_final, rf_pred, average='weighted')
rf_cv_scores = cross_val_score(rf_model, X_train_final, y_train_final, cv=5, scoring='accuracy')
rf_train_time = time.time() - start_time

print(f"Accuracy: {rf_accuracy:.4f}")
print(f"F1 Score (weighted): {rf_f1:.4f}")
print(f"CV Accuracy Mean: {rf_cv_scores.mean():.4f} (+/- {rf_cv_scores.std():.4f})")
print(f"Total Training & Tuning Time: {rf_train_time:.2f} seconds")
print("\nClassification Report:")
print(classification_report(y_test_final, rf_pred, target_names=le.classes_))


# %%

# ===== دالة الهدف لـ Optuna =====
def objective_lr(trial):
    # اقتراح معاملات للتحسين
    params = {
        'C': trial.suggest_loguniform('C', 1e-4, 10.0),  # معكوس قوة التنظيم
        'solver': trial.suggest_categorical('solver', ['lbfgs', 'saga', 'newton-cg']),
        'max_iter': 1000,
        'multi_class': 'multinomial',
        'random_state': 42,
        'n_jobs': -1 if trial.suggest_categorical('solver', ['lbfgs', 'saga', 'newton-cg']) != 'newton-cg' else None
    }
    model = LogisticRegression(**params)
    model.fit(X_train_final, y_train_final)
    preds = model.predict(X_val_final)
    f1 = f1_score(y_val_final, preds, average='weighted')
    return f1

print("=== Starting Optuna Hyperparameter Tuning for Logistic Regression ===")
start_time = time.time()

study_lr = optuna.create_study(direction='maximize')
study_lr.optimize(objective_lr, n_trials=50)

print("✅ Best LR F1 Score:", study_lr.best_value)
print("✅ Best LR Parameters:", study_lr.best_trial.params)

# ===== تدريب النموذج النهائي باستخدام أفضل المعاملات =====
print("\n=== Training Final Logistic Regression with Best Params ===")

best_params = study_lr.best_trial.params
best_params['max_iter'] = 1000
best_params['multi_class'] = 'multinomial'
best_params['random_state'] = 42
if best_params['solver'] != 'newton-cg':
    best_params['n_jobs'] = -1
else:
    best_params['n_jobs'] = None

lr_model = LogisticRegression(**best_params)
lr_model.fit(X_train_final, y_train_final)

# تقييم على مجموعة الاختبار
lr_pred = lr_model.predict(X_test_final)

lr_accuracy = accuracy_score(y_test_final, lr_pred)
lr_f1 = f1_score(y_test_final, lr_pred, average='weighted')
lr_cv_scores = cross_val_score(lr_model, X_train_final, y_train_final, cv=5, scoring='accuracy')
lr_train_time = time.time() - start_time

print(f"Accuracy: {lr_accuracy:.4f}")
print(f"F1 Score (weighted): {lr_f1:.4f}")
print(f"CV Accuracy Mean: {lr_cv_scores.mean():.4f} (+/- {lr_cv_scores.std():.4f})")
print(f"Total Training & Tuning Time: {lr_train_time:.2f} seconds")
print("\nClassification Report:")
print(classification_report(y_test_final, lr_pred, target_names=le.classes_))


# %%
# ===== دالة الهدف لـ Optuna =====
def objective_knn(trial):
    params = {
        'n_neighbors': trial.suggest_int('n_neighbors', 1, 30),
        'weights': trial.suggest_categorical('weights', ['uniform', 'distance']),
        'p': trial.suggest_int('p', 1, 2)  # 1 = Manhattan, 2 = Euclidean
    }
    model = KNeighborsClassifier(**params)
    model.fit(X_train_final, y_train_final)
    preds = model.predict(X_val_final)
    f1 = f1_score(y_val_final, preds, average='weighted')
    return f1

print("=== Starting Optuna Hyperparameter Tuning for KNN ===")
start_time = time.time()

study_knn = optuna.create_study(direction='maximize')
study_knn.optimize(objective_knn, n_trials=50)

print("✅ Best KNN F1 Score:", study_knn.best_value)
print("✅ Best KNN Parameters:", study_knn.best_trial.params)

# ===== تدريب النموذج النهائي باستخدام أفضل المعاملات =====
print("\n=== Training Final KNN with Best Params ===")

best_params = study_knn.best_trial.params
knn_model = KNeighborsClassifier(**best_params)
knn_model.fit(X_train_final, y_train_final)

# تقييم على مجموعة الاختبار
knn_pred = knn_model.predict(X_test_final)

knn_accuracy = accuracy_score(y_test_final, knn_pred)
knn_f1 = f1_score(y_test_final, knn_pred, average='weighted')
knn_cv_scores = cross_val_score(knn_model, X_train_final, y_train_final, cv=5, scoring='accuracy')
knn_train_time = time.time() - start_time

print(f"Accuracy: {knn_accuracy:.4f}")
print(f"F1 Score (weighted): {knn_f1:.4f}")
print(f"CV Accuracy Mean: {knn_cv_scores.mean():.4f} (+/- {knn_cv_scores.std():.4f})")
print(f"Total Training & Tuning Time: {knn_train_time:.2f} seconds")
print("\nClassification Report:")
print(classification_report(y_test_final, knn_pred, target_names=le.classes_))


# %%
# ترميز الأصناف (لو لم يتم ترميزها مسبقًا)
le = LabelEncoder()
y_train_enc = le.fit_transform(y_train_final)
y_val_enc = le.transform(y_val_final)
y_test_enc = le.transform(y_test_final)

# ===== دالة الهدف لـ Optuna =====
def objective_lgb(trial):
    params = {
        'num_leaves': trial.suggest_int('num_leaves', 20, 150),
        'max_depth': trial.suggest_int('max_depth', 5, 50),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'n_estimators': trial.suggest_int('n_estimators', 100, 1000, step=100),
        'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'random_state': 42,
        'n_jobs': -1
    }
    model = LGBMClassifier(**params)
    model.fit(X_train_final, y_train_enc)
    preds = model.predict(X_val_final)
    f1 = f1_score(y_val_enc, preds, average='weighted')
    return f1

print("\n=== Starting Optuna Hyperparameter Tuning for LightGBM ===")
start_time = time.time()

study_lgb = optuna.create_study(direction='maximize')
study_lgb.optimize(objective_lgb, n_trials=5)

print("\n✅ Best LightGBM F1 Score:", study_lgb.best_value)
print("✅ Best LightGBM Parameters:", study_lgb.best_trial.params)

# ===== تدريب النموذج النهائي باستخدام أفضل المعاملات =====
print("\n=== Training Final LightGBM with Best Params ===")

best_params = study_lgb.best_trial.params
lgb_model = LGBMClassifier(**best_params)
lgb_model.fit(X_train_final, y_train_enc)

# تقييم على مجموعة التدريب
lgb_train_pred = lgb_model.predict(X_train_final)
train_accuracy = accuracy_score(y_train_enc, lgb_train_pred)
train_f1 = f1_score(y_train_enc, lgb_train_pred, average='weighted')

# تقييم على مجموعة الاختبار
lgb_pred = lgb_model.predict(X_test_final)
lgb_accuracy = accuracy_score(y_test_enc, lgb_pred)
lgb_f1 = f1_score(y_test_enc, lgb_pred, average='weighted')
lgb_cv_scores = cross_val_score(lgb_model, X_train_final, y_train_enc, cv=5, scoring='accuracy')
lgb_train_time = time.time() - start_time

print(f"\n✅ Train Accuracy: {train_accuracy:.4f}")
print(f"✅ Train F1 Score: {train_f1:.4f}")
print(f"\n✅ Test Accuracy: {lgb_accuracy:.4f}")
print(f"✅ Test F1 Score (weighted): {lgb_f1:.4f}")
print(f"✅ CV Accuracy Mean: {lgb_cv_scores.mean():.4f} (+/- {lgb_cv_scores.std():.4f})")
print(f"⏱️ Total Training & Tuning Time: {lgb_train_time:.2f} seconds")

print("\n📄 Classification Report:")
print(classification_report(y_test_final, le.inverse_transform(lgb_pred), target_names=le.classes_))

# ===== مصفوفة الالتباس =====
cm = confusion_matrix(y_test_final, le.inverse_transform(lgb_pred))
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=le.classes_,
            yticklabels=le.classes_)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix - LightGBM (Tuned)')
plt.tight_layout()
plt.show()


# %%

le = LabelEncoder()
y_train_enc = le.fit_transform(y_train_final)
y_val_enc = le.transform(y_val_final)
y_test_enc = le.transform(y_test_final)
num_classes = len(le.classes_)

# ===== دالة الهدف لـ Optuna =====
def objective_xgb(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 50, 300),
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'gamma': trial.suggest_float('gamma', 0, 5),
        'reg_alpha': trial.suggest_float('reg_alpha', 0, 5),
        'reg_lambda': trial.suggest_float('reg_lambda', 0, 5),
        'random_state': 42,
        'objective': 'multi:softmax',
        'num_class': num_classes
    }

    model = xgb.XGBClassifier(**params, verbosity=0)
    model.fit(X_train_final, y_train_enc)
    preds = model.predict(X_val_final)
    f1 = f1_score(y_val_enc, preds, average='weighted')
    return f1

print("\n=== Starting Optuna Hyperparameter Tuning for XGBoost ===")
start_time = time.time()

study_xgb = optuna.create_study(direction='maximize')
study_xgb.optimize(objective_xgb, n_trials=50)

print("\n✅ Best XGBoost F1 Score:", study_xgb.best_value)
print("✅ Best XGBoost Parameters:", study_xgb.best_trial.params)

# ===== تدريب النموذج النهائي باستخدام أفضل المعاملات =====
print("\n=== Training Final XGBoost with Best Params ===")

best_params = study_xgb.best_trial.params
xgb_model = xgb.XGBClassifier(**best_params, verbosity=0)
xgb_model.fit(X_train_final, y_train_enc)

# تقييم على مجموعة الاختبار
xgb_pred_enc = xgb_model.predict(X_test_final)

xgb_accuracy = accuracy_score(y_test_enc, xgb_pred_enc)
xgb_f1 = f1_score(y_test_enc, xgb_pred_enc, average='weighted')
xgb_cv_scores = cross_val_score(xgb_model, X_train_final, y_train_enc, cv=5, scoring='accuracy')
xgb_train_time = time.time() - start_time

# فك التشفير للتقرير النهائي
xgb_pred = le.inverse_transform(xgb_pred_enc)

print(f"\nAccuracy: {xgb_accuracy:.4f}")
print(f"F1 Score (weighted): {xgb_f1:.4f}")
print(f"CV Accuracy Mean: {xgb_cv_scores.mean():.4f} (+/- {xgb_cv_scores.std():.4f})")
print(f"Total Training & Tuning Time: {xgb_train_time:.2f} seconds")
print("\nClassification Report:")
print(classification_report(y_test_final, xgb_pred, target_names=le.classes_))


# %% [markdown]
# Random Forest

# %%

best_params = {
    'n_estimators': 500,
    'max_depth': 30,
    'min_samples_split': 5,
    'min_samples_leaf': 2,
    'max_features': 'sqrt',
    'bootstrap': True,
    'random_state': 42,
    'n_jobs': -1,
    'class_weight': 'balanced'  
}

print("=== Training Final Random Forest Model with Best Parameters ===")
start_time = time.time()


rf_model = RandomForestClassifier(**best_params)


rf_model.fit(X_train_final, y_train_final)


rf_pred = rf_model.predict(X_test_final)


rf_accuracy = accuracy_score(y_test_final, rf_pred)
rf_f1 = f1_score(y_test_final, rf_pred, average='weighted')


skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
rf_cv_scores = cross_val_score(rf_model, X_train_final, y_train_final, cv=skf, scoring='accuracy')

rf_train_time = time.time() - start_time


print(f"✅ Accuracy: {rf_accuracy:.4f}")
print(f"✅ F1 Score (weighted): {rf_f1:.4f}")
print(f"✅ CV Accuracy Mean: {rf_cv_scores.mean():.4f} (+/- {rf_cv_scores.std():.4f})")
print(f"⏱️ Total Training Time: {rf_train_time:.2f} seconds")


present_labels = np.unique(y_test_final)


if np.issubdtype(present_labels.dtype, np.integer):
    target_names = le.classes_[present_labels]
else:

    target_names = present_labels

print("\n📊 Classification Report:")
print(classification_report(
    y_test_final,
    rf_pred,
    labels=present_labels,
    target_names=target_names
))


cm = confusion_matrix(y_test_final, rf_pred, labels=present_labels)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=target_names,
            yticklabels=target_names)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix - Random Forest')
plt.tight_layout()
plt.show()


# %% [markdown]
# LogisticRegression

# %%

print("=== Training Logistic Regression with Fixed Parameters ===")
start_time = time.time()

# إعداد النموذج
lr_model = LogisticRegression(
    C=1.0,
    solver='lbfgs',
    max_iter=1000,
    # multi_class='multinomial',
    random_state=42,
    n_jobs=-1
)

# تدريب النموذج
lr_model.fit(X_train_final, y_train_final)

# التنبؤ على مجموعة الاختبار
lr_pred = lr_model.predict(X_test_final)

# حساب المقاييس
lr_accuracy = accuracy_score(y_test_final, lr_pred)
lr_f1 = f1_score(y_test_final, lr_pred, average='weighted')
lr_cv_scores = cross_val_score(lr_model, X_train_final, y_train_final, cv=5, scoring='accuracy')

lr_train_time = time.time() - start_time

print(f"\n✅ Accuracy: {lr_accuracy:.4f}")
print(f"✅ F1 Score (weighted): {lr_f1:.4f}")
print(f"✅ CV Accuracy Mean: {lr_cv_scores.mean():.4f} (+/- {lr_cv_scores.std():.4f})")
print(f"⏱️ Total Training Time: {lr_train_time:.2f} seconds")

# استخراج الفئات الحقيقية الموجودة في y_test_final
present_labels = np.unique(y_test_final)

# تحديد أسماء الفئات المناسبة للـ classification_report والـ confusion_matrix
if np.issubdtype(present_labels.dtype, np.integer):
    target_names = le.classes_[present_labels]
else:
    target_names = present_labels

print("\n📄 Classification Report:")
print(classification_report(
    y_test_final,
    lr_pred,
    labels=present_labels,
    target_names=target_names
))

# مصفوفة الالتباس (Confusion Matrix)
cm = confusion_matrix(y_test_final, lr_pred, labels=present_labels)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=target_names,
            yticklabels=target_names)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix - Logistic Regression')
plt.tight_layout()
plt.show()


# %%

# 1. Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_final)
X_test_scaled = scaler.transform(X_test_final)

# 2. GridSearch لتحديد أفضل المعاملات
param_grid = {
    'n_neighbors': range(1, 50, 2),
    'weights': ['uniform', 'distance'],
    'p': [1, 2]
}

print("=== Running GridSearchCV for KNN Hyperparameter Tuning ===")
knn = KNeighborsClassifier()
grid = GridSearchCV(knn, param_grid, cv=5, scoring='f1_weighted', n_jobs=-1)
start_time = time.time()
grid.fit(X_train_scaled, y_train_final)
print(f"⏱️ Tuning Time: {time.time() - start_time:.2f} seconds")

print("✅ Best params:", grid.best_params_)
print("✅ Best CV F1 Score:", grid.best_score_)

# 3. تدريب النموذج النهائي بأفضل المعاملات
best_params = grid.best_params_
knn_model = KNeighborsClassifier(**best_params)
knn_model.fit(X_train_scaled, y_train_final)

# 4. تقييم على مجموعة الاختبار
knn_pred = knn_model.predict(X_test_scaled)

knn_accuracy = accuracy_score(y_test_final, knn_pred)
knn_f1 = f1_score(y_test_final, knn_pred, average='weighted')
knn_cv_scores = cross_val_score(knn_model, X_train_scaled, y_train_final, cv=5, scoring='accuracy')

print(f"\n✅ Accuracy: {knn_accuracy:.4f}")
print(f"✅ F1 Score (weighted): {knn_f1:.4f}")
print(f"✅ CV Accuracy Mean: {knn_cv_scores.mean():.4f} (+/- {knn_cv_scores.std():.4f})")

# 5. عرض التقرير والمصفوفة
present_labels = np.unique(y_test_final)
if np.issubdtype(present_labels.dtype, np.integer):
    target_names = le.classes_[present_labels]
else:
    target_names = present_labels

print("\n📄 Classification Report:")
print(classification_report(y_test_final, knn_pred, labels=present_labels, target_names=target_names))

cm = confusion_matrix(y_test_final, knn_pred, labels=present_labels)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=target_names,
            yticklabels=target_names)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix - KNN')
plt.tight_layout()
plt.show()


# %%
# ترميز الأصناف
le = LabelEncoder()
y_train_enc = le.fit_transform(y_train_final)
y_test_enc = le.transform(y_test_final)
num_classes = len(le.classes_)

# أفضل المعاملات التي حصلت عليها من Optuna
best_params = {
    'n_estimators': 50,
    'max_depth': 4,
    'learning_rate': 0.24412594992746706,
    'subsample': 0.983715971923927,
    'colsample_bytree': 0.9868267221113931,
    'gamma': 0.666490943227223,
    'reg_alpha': 1.9018530608935051,
    'reg_lambda': 2.8599375841754995,
    'random_state': 42,
    'objective': 'multi:softmax',
    'num_class': num_classes,
    'verbosity': 0
}

print("\n=== Training Final XGBoost with Best Params (No Optuna) ===")
start_time = time.time()

xgb_model = xgb.XGBClassifier(**best_params)
xgb_model.fit(X_train_final, y_train_enc)

# تقييم على مجموعة التدريب
xgb_train_pred_enc = xgb_model.predict(X_train_final)
xgb_train_accuracy = accuracy_score(y_train_enc, xgb_train_pred_enc)
xgb_train_f1 = f1_score(y_train_enc, xgb_train_pred_enc, average='weighted')

print(f"\n✅ Train Accuracy: {xgb_train_accuracy:.4f}")
print(f"✅ Train F1 Score (weighted): {xgb_train_f1:.4f}")

# تقييم على مجموعة الاختبار
xgb_pred_enc = xgb_model.predict(X_test_final)

xgb_accuracy = accuracy_score(y_test_enc, xgb_pred_enc)
xgb_f1 = f1_score(y_test_enc, xgb_pred_enc, average='weighted')
xgb_cv_scores = cross_val_score(xgb_model, X_train_final, y_train_enc, cv=5, scoring='accuracy')
xgb_train_time = time.time() - start_time

# فك التشفير للتقرير النهائي
xgb_pred = le.inverse_transform(xgb_pred_enc)

print(f"\n✅ Test Accuracy: {xgb_accuracy:.4f}")
print(f"✅ Test F1 Score (weighted): {xgb_f1:.4f}")
print(f"✅ CV Accuracy Mean: {xgb_cv_scores.mean():.4f} (+/- {xgb_cv_scores.std():.4f})")
print(f"✅ Total Training Time: {xgb_train_time:.2f} seconds")

# استخراج الفئات الموجودة في بيانات الاختبار
present_labels = np.unique(y_test_final)
target_names = present_labels.astype(str)

print("\n📄 Classification Report:")
print(classification_report(y_test_final, xgb_pred, labels=present_labels, target_names=target_names))

# مصفوفة الالتباس
cm = confusion_matrix(y_test_final, xgb_pred, labels=present_labels)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=target_names,
            yticklabels=target_names)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix - XGBoost')
plt.tight_layout()
plt.show()


# %%
# ترميز الأصناف
le = LabelEncoder()
y_train_enc = le.fit_transform(y_train_final)
y_test_enc = le.transform(y_test_final)
num_classes = len(le.classes_)

# تحويل البيانات إلى DMatrix (واجهة XGBoost الأصلية)
dtrain = xgb.DMatrix(X_train_final, label=y_train_enc)
dvalid = xgb.DMatrix(X_test_final, label=y_test_enc)

# إعداد المعاملات بما في ذلك L1 و L2 والتوقف المبكر
params = {
    'max_depth': 4,
    'learning_rate': 0.244,
    'subsample': 0.9837,
    'colsample_bytree': 0.9868,
    'gamma': 0.666,
    'reg_alpha': 2,  # L1 regularization
    'reg_lambda': 3,  # L2 regularization
    'objective': 'multi:softmax',
    'num_class': num_classes,
    'eval_metric': 'mlogloss',
    'verbosity': 0,
    'seed': 42
}

evals = [(dtrain, 'train'), (dvalid, 'valid')]

print("\n🚀 Training XGBoost Model with EarlyStopping...")

start_time = time.time()

# تدريب النموذج مع EarlyStopping
bst = xgb.train(
    params=params,
    dtrain=dtrain,
    num_boost_round=200,
    evals=evals,
    callbacks=[EarlyStopping(rounds=20, save_best=True)]
)

train_time = time.time() - start_time

# التنبؤ على بيانات التدريب
y_train_pred_enc = bst.predict(dtrain)
train_acc = accuracy_score(y_train_enc, y_train_pred_enc)
train_f1 = f1_score(y_train_enc, y_train_pred_enc, average='weighted')

print(f"\n✅ Train Accuracy: {train_acc:.4f}")
print(f"✅ Train F1 Score: {train_f1:.4f}")

# التنبؤ على بيانات الاختبار
y_test_pred_enc = bst.predict(dvalid)
test_acc = accuracy_score(y_test_enc, y_test_pred_enc)
test_f1 = f1_score(y_test_enc, y_test_pred_enc, average='weighted')

# فك ترميز التوقعات لتقرير التصنيف
y_test_pred = le.inverse_transform(y_test_pred_enc.astype(int))

print(f"\n✅ Test Accuracy: {test_acc:.4f}")
print(f"✅ Test F1 Score: {test_f1:.4f}")
print(f"⏱️ Training Time: {train_time:.2f} seconds")

# التقرير التفصيلي
print("\n📄 Classification Report:")
print(classification_report(y_test_final, y_test_pred))

# مصفوفة الالتباس
cm = confusion_matrix(y_test_final, y_test_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=np.unique(y_test_final).astype(str),
            yticklabels=np.unique(y_test_final).astype(str))
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix - XGBoost')
plt.tight_layout()
plt.show()


# %%

# ترميز الأصناف
le = LabelEncoder()
y_train_enc = le.fit_transform(y_train_final)
y_test_enc = le.transform(y_test_final)
num_classes = len(le.classes_)

# تحويل البيانات إلى LightGBM Dataset
train_data = lgb.Dataset(X_train_final, label=y_train_enc)
valid_data = lgb.Dataset(X_test_final, label=y_test_enc, reference=train_data)

# إعداد المعاملات
params = {
    'objective': 'multiclass',
    'num_class': num_classes,
    'metric': 'multi_logloss',
    'learning_rate': 0.244,
    'max_depth': 4,
    'subsample': 0.9837,
    'colsample_bytree': 0.9868,
    'lambda_l1': 2,  # L1 regularization
    'lambda_l2': 3,  # L2 regularization
    'verbose': -1,
    'seed': 42
}

print("\n🚀 Training LightGBM Model with EarlyStopping...")
start_time = time.time()

bst = lgb.train(
    params,
    train_data,
    num_boost_round=200,
    valid_sets=[train_data, valid_data],
    valid_names=['train', 'valid'],
    callbacks=[
        lgb.early_stopping(stopping_rounds=20),
        lgb.log_evaluation(0)  # disable eval logging
    ]
)



train_time = time.time() - start_time

# التنبؤ على بيانات التدريب
y_train_pred_enc = np.argmax(bst.predict(X_train_final, num_iteration=bst.best_iteration), axis=1)
train_acc = accuracy_score(y_train_enc, y_train_pred_enc)
train_f1 = f1_score(y_train_enc, y_train_pred_enc, average='weighted')

print(f"\n✅ Train Accuracy: {train_acc:.4f}")
print(f"✅ Train F1 Score: {train_f1:.4f}")

# التنبؤ على بيانات الاختبار
y_test_pred_enc = np.argmax(bst.predict(X_test_final, num_iteration=bst.best_iteration), axis=1)
test_acc = accuracy_score(y_test_enc, y_test_pred_enc)
test_f1 = f1_score(y_test_enc, y_test_pred_enc, average='weighted')

# فك ترميز التوقعات لتقرير التصنيف
y_test_pred = le.inverse_transform(y_test_pred_enc)

print(f"\n✅ Test Accuracy: {test_acc:.4f}")
print(f"✅ Test F1 Score: {test_f1:.4f}")
print(f"⏱️ Training Time: {train_time:.2f} seconds")

# التقرير التفصيلي
print("\n📄 Classification Report:")
print(classification_report(y_test_final, y_test_pred))

# مصفوفة الالتباس
cm = confusion_matrix(y_test_final, y_test_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=np.unique(y_test_final).astype(str),
            yticklabels=np.unique(y_test_final).astype(str))
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix - LightGBM')
plt.tight_layout()
plt.show()


# %%

# ترميز الأصناف
le = LabelEncoder()
y_train_enc = le.fit_transform(y_train_final)
y_test_enc = le.transform(y_test_final)
num_classes = len(le.classes_)

# تحويل البيانات إلى LightGBM Dataset
def get_datasets():
    train_data = lgb.Dataset(X_train_final, label=y_train_enc)
    valid_data = lgb.Dataset(X_test_final, label=y_test_enc, reference=train_data)
    return train_data, valid_data

# دالة الهدف لاوبتونا
def objective(trial):
    param = {
        'objective': 'multiclass',
        'num_class': num_classes,
        'metric': 'multi_logloss',
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'subsample': trial.suggest_float('subsample', 0.7, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.7, 1.0),
        'lambda_l1': trial.suggest_float('lambda_l1', 0.0, 5.0),
        'lambda_l2': trial.suggest_float('lambda_l2', 0.0, 5.0),
        'verbose': -1,
        'seed': 42
    }

    dtrain, dvalid = get_datasets()

    model = lgb.train(
        param,
        dtrain,
        num_boost_round=200,
        valid_sets=[dvalid],
        valid_names=['valid'],
        callbacks=[
            lgb.early_stopping(stopping_rounds=20),
            lgb.log_evaluation(0)
        ]
    )

    preds = model.predict(X_test_final, num_iteration=model.best_iteration)
    preds_enc = np.argmax(preds, axis=1)
    return f1_score(y_test_enc, preds_enc, average='weighted')

# تنفيذ التجربة
print("\n🎯 Running Optuna Optimization...")
study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=30)

print("\n🏆 Best Trial:")
print(study.best_trial)

# استخدام أفضل معلمات
best_params = study.best_trial.params
best_params.update({
    'objective': 'multiclass',
    'num_class': num_classes,
    'metric': 'multi_logloss',
    'verbose': -1,
    'seed': 42
})

print("\n🚀 Training LightGBM Model with Best Optuna Params...")
start_time = time.time()

train_data = lgb.Dataset(X_train_final, label=y_train_enc)
valid_data = lgb.Dataset(X_test_final, label=y_test_enc, reference=train_data)

bst = lgb.train(
    best_params,
    train_data,
    num_boost_round=200,
    valid_sets=[train_data, valid_data],
    valid_names=['train', 'valid'],
    callbacks=[
        lgb.early_stopping(stopping_rounds=20),
        lgb.log_evaluation(0)
    ]
)

train_time = time.time() - start_time

# التنبؤ على بيانات التدريب
y_train_pred_enc = np.argmax(bst.predict(X_train_final, num_iteration=bst.best_iteration), axis=1)
train_acc = accuracy_score(y_train_enc, y_train_pred_enc)
train_f1 = f1_score(y_train_enc, y_train_pred_enc, average='weighted')

print(f"\n✅ Train Accuracy: {train_acc:.4f}")
print(f"✅ Train F1 Score: {train_f1:.4f}")

# التنبؤ على بيانات الاختبار
y_test_pred_enc = np.argmax(bst.predict(X_test_final, num_iteration=bst.best_iteration), axis=1)
test_acc = accuracy_score(y_test_enc, y_test_pred_enc)
test_f1 = f1_score(y_test_enc, y_test_pred_enc, average='weighted')

# فك ترميز التوقعات لتقرير التصنيف
y_test_pred = le.inverse_transform(y_test_pred_enc)

print(f"\n✅ Test Accuracy: {test_acc:.4f}")
print(f"✅ Test F1 Score: {test_f1:.4f}")
print(f"⏱️ Training Time: {train_time:.2f} seconds")

# التقرير التفصيلي
print("\n📄 Classification Report:")
print(classification_report(y_test_final, y_test_pred))

# مصفوفة الالتباس
cm = confusion_matrix(y_test_final, y_test_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=np.unique(y_test_final).astype(str),
            yticklabels=np.unique(y_test_final).astype(str))
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix - LightGBM')
plt.tight_layout()
plt.show()


# %%

# ترميز الأصناف
le = LabelEncoder()
y_train_enc = le.fit_transform(y_train_final)
y_test_enc = le.transform(y_test_final)
num_classes = len(le.classes_)

# تحويل البيانات إلى LightGBM Dataset
train_data = lgb.Dataset(X_train_final, label=y_train_enc)
valid_data = lgb.Dataset(X_test_final, label=y_test_enc, reference=train_data)

# إعداد المعاملات بناءً على أفضل تجربة من Optuna
params = {
    'objective': 'multiclass',
    'num_class': num_classes,
    'metric': 'multi_logloss',
    'learning_rate': 0.21114973845732665,
    'max_depth': 5,
    'subsample': 0.893851815794293,
    'colsample_bytree': 0.7886126482714202,
    'lambda_l1': 2.715476677132733,
    'lambda_l2': 3.3323310378981215,
    'verbose': -1,
    'seed': 42
}

print("\n🚀 Training LightGBM Model with Best Parameters...")
start_time = time.time()

bst = lgb.train(
    params,
    train_data,
    num_boost_round=200,
    valid_sets=[train_data, valid_data],
    valid_names=['train', 'valid'],
    callbacks=[
        lgb.early_stopping(stopping_rounds=20),
        lgb.log_evaluation(0)
    ]
)

train_time = time.time() - start_time

# التنبؤ على بيانات التدريب
y_train_pred_enc = np.argmax(bst.predict(X_train_final, num_iteration=bst.best_iteration), axis=1)
train_acc = accuracy_score(y_train_enc, y_train_pred_enc)
train_f1 = f1_score(y_train_enc, y_train_pred_enc, average='weighted')

print(f"\n✅ Train Accuracy: {train_acc:.4f}")
print(f"✅ Train F1 Score: {train_f1:.4f}")

# التنبؤ على بيانات الاختبار
y_test_pred_enc = np.argmax(bst.predict(X_test_final, num_iteration=bst.best_iteration), axis=1)
test_acc = accuracy_score(y_test_enc, y_test_pred_enc)
test_f1 = f1_score(y_test_enc, y_test_pred_enc, average='weighted')

# فك ترميز التوقعات لتقرير التصنيف
y_test_pred = le.inverse_transform(y_test_pred_enc)

print(f"\n✅ Test Accuracy: {test_acc:.4f}")
print(f"✅ Test F1 Score: {test_f1:.4f}")
print(f"⏱️ Training Time: {train_time:.2f} seconds")

# التقرير التفصيلي
print("\n📄 Classification Report:")
print(classification_report(y_test_final, y_test_pred))

# مصفوفة الالتباس
cm = confusion_matrix(y_test_final, y_test_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=np.unique(y_test_final).astype(str),
            yticklabels=np.unique(y_test_final).astype(str))
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix - LightGBM')
plt.tight_layout()
plt.show()


# %%



