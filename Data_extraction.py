import pandas as pd
import re


def clean_data(text):
    remov = ['(High One)',  '(The Cool One)',
  '(Sometimes Gay)',     '(Absent Father)',        '(A.G.O.A.T.)',
    '(Big D Randy)',
     '(Predator)','(Hater)', '+27 68 729 8060','+27 65 945 4135',
      '(G.O.A.T.)', '+260 572912169', '+260 962905568','+1 (289) 788-5984']
    
    u = r'[\u200b-\u200f\u2060\ufeff]'
    url = r'(https?://)?(www\.)?[a-zA-Z0-9-]+\.[a-zA-Z]{2,}'

    text = re.sub(r'@', "", text)
    text = re.sub(u, "", text)
    text = re.sub(url, "", text)
    #text = re.sub("<Media omitted>|<media omitted>", "", text, re.IGNORECASE)
    text = re.sub("<This message was edited>", "", text)
    text = re.sub(r'\b\S+\s+edited this message\b',"", text, re.IGNORECASE)

    for i in remov:
        text = text.replace(i, "")

    return text

def read_file(filepath):
    with open(filepath, "r", encoding="utf-8") as file:
        lines = file.read()

    pattern = r'(\d{2}/\d{2}/\d{2}, \d{2}:\d{2}) - (.*?):(.*)'
    messages = re.findall(pattern, lines)
    content = str()

    for _,_,message in messages:
        if ("<Media omitted>" not in message 
            and "<sticker omitted>" not in message 
            and "<audio omitted>" not in message
            and '<voice message omitted>' not in message
            and "<video omitted>" not in message
            and "<image omitted>" not in message):
    
            message = clean_data(message)
            content += message
    
    return content

def read_fil(file):
    with open(file, "r", encoding="utf-8") as f:
        content = f.read()

    pattern = (
        r'(?m)^\[(\d{1,2}/\d{1,2}/\d{2}, '
        r'\d{1,2}:\d{2}:\d{2} [AP]M)\] '
        r'([^:]+): (.*?)(?=^\[\d{1,2}/\d{1,2}/\d{2}, |\Z)'
    )

    messages = re.findall(pattern, content, flags=re.DOTALL)

    text = str()

    for _,_,message in messages:
        if ("<Media omitted>" not in message 
            and "<sticker omitted>" not in message 
            and "<audio omitted>" not in message
            and '<voice message omitted>' not in message
            and "<video omitted>" not in message
            and "<image omitted>" not in message):
            message = clean_data(message)
            text += message

    return text


data = read_fil("D/chat.txt")
gaming = read_fil("D/gam.txt")
text_seq = data + gaming
