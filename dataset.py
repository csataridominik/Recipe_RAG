
from typing import Optional
from datasets import DatasetDict, Dataset
from datasets import load_dataset
from tqdm import tqdm



def load_recipe_dataset() -> DatasetDict | None:
    try:
        ds: DatasetDict = load_dataset("gossminn/wikibooks-cookbook")
        print('Dataset loaded.')
        return ds
    except Exception as e:
        print(f"Dataset not found or failed to load: {e}")
        return None
    

def clean_text(text_lines: list[dict]) -> str:
    text: str = ""
    
    section_checker: str = '' # If its the first time we have entered a section than we append the section name to the final string otherwise throw away.
    for line in text_lines:

        # The summary section is None type, to help llm i named it Summary:...
        if line['section'] is None: 
            text = ''.join((text, ' Summary:',' \n ', line['text']))
            section_checker = line['section']
        elif line['section'] != section_checker:
            text = ''.join((text,' \n ', line['section'],' \n ', line['text']))
            section_checker = line['section']
        else:
            text = ''.join((text,line['text']))
    
    return text


def preprocess_dataset(dataset:DatasetDict ,max_iter:int = -1) -> list[str]:
    recipe_items: dict = dataset['main']['recipe_data']

    recipes: list[str] = []

    for idx,item in tqdm(enumerate(recipe_items)):
        if idx == max_iter:
            return recipes

        title: str = item['title']
        
        text_lines: str = clean_text(item['text_lines'])
        #infobox: str = (sample_recipe_data['infobox'],'category','servings') # 'category','servings' are not important data so we will not use them
        current_recipe:str  = ''.join((title,' \n ', text_lines))
        recipes.append(current_recipe)
        
    return recipes


if __name__ == '__main__':
    ds: DatasetDict = load_recipe_dataset()
