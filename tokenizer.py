import json
import os

class Vocab():
    def __init__(self, path):
        with open(path, 'r', encoding='utf-8') as f:
            self.token_to_id = json.load(f)
        self.id_to_token = {v: k for k, v in self.token_to_id.items()}
    
    def encode(self, text):
        if isinstance(text, str):
            return [self.token_to_id[token] for token in text.lower().split()]
        elif isinstance(text, list):
            # 递归调用，直到遇到str类型为止
            if text:
                return [self.encode(token) for token in text]
            else:
                return []
        else:
            raise TypeError(f'text must be str or list, got {type(text)}')
    
    def decode(self, ids):
        if isinstance(ids, int):
            return self.id_to_token[ids]
        elif isinstance(ids, list):
            # 递归调用，直到遇到int类型为止
            if ids:
                return [self.decode(id) for id in ids]
            else:
                return []
        else:
            raise TypeError(f'ids must be int or list, got {type(ids)}')


class Tokenizer():
    def __init__(self, _path):
        vocab_path = os.path.join(_path, 'vocab.json')
        tok_path = os.path.join(_path, 'tokenizer.json')
        tok_config_path = os.path.join(_path, 'tokenizer_config.json')
        
        self.vocab = Vocab(vocab_path)
    
    def encode(self, text):
        return self.vocab.encode(text)
    
    def decode(self, ids):
        return self.vocab.decode(ids)   



if __name__ == '__main__':
    vocab = Vocab('./Qwen3-0.6B/vocab.json')
    text = "Hello world"
    encoded = vocab.encode(text)
    print(f'Encoded: {encoded}')
    decoded = vocab.decode(encoded)
    print(f'Decoded: {decoded}')
