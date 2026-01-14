import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

def create_user_item_matrix(df):
    """
    Creates a user-item matrix from the tourism data.

    Args:
        df (pandas.DataFrame): The tourism data, expected to have 'User_Id',
                               'Place_Id', and 'Place_Ratings' columns.

    Returns:
        pandas.DataFrame: The user-item matrix with places as columns and users as rows.
    """
    user_item_matrix = df.pivot_table(index='User_Id', columns='Place_Id', values='Place_Ratings').fillna(0)
    return user_item_matrix

def get_recommendations(place_name, df, top_n=5):
    """
    Generates a list of recommended places based on item-based collaborative filtering.

    Args:
        place_name (str): The name of the place to get recommendations for.
        df (pandas.DataFrame): The tourism data.
        top_n (int): The number of recommendations to return.

    Returns:
        list: A list of recommended place names. Returns an error message if the
              place is not found.
    """
    # Create a mapping between Place_Id and Place_Name
    place_id_to_name = df.set_index('Place_Id')['Place_Name'].to_dict()
    place_name_to_id = {v: k for k, v in place_id_to_name.items()}

    if place_name not in place_name_to_id:
        return [f"Place '{place_name}' not found in the dataset."]

    # Get the ID for the input place
    target_place_id = place_name_to_id[place_name]

    # Create the user-item matrix
    user_item_matrix = create_user_item_matrix(df)

    # Create item-item similarity matrix using cosine similarity
    item_similarity = cosine_similarity(user_item_matrix.T)
    item_similarity_df = pd.DataFrame(item_similarity, index=user_item_matrix.columns, columns=user_item_matrix.columns)

    # Get similarity scores for the target place
    similar_scores = item_similarity_df[target_place_id]

    # Sort the scores and get the top N similar places (excluding the place itself)
    recommended_place_ids = similar_scores.sort_values(ascending=False).iloc[1:top_n+1].index

    # Convert place IDs back to names
    recommended_places = [place_id_to_name[pid] for pid in recommended_place_ids]

    return recommended_places
