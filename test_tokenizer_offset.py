from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained('Qwen/Qwen3.5-4B')
print('Fast tokenizer:', tok.is_fast)
res = tok('Hello world! How are you?', return_offsets_mapping=True)
print('Offsets:', res['offset_mapping'][:5])
