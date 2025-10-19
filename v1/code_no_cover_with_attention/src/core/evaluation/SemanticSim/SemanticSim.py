from sentence_transformers import SentenceTransformer, util

class SemanticSim:
    def __init__(self, model_name="distiluse-base-multilingual-cased-v1"):
        self.model = SentenceTransformer(model_name)

    def compute_score(self, gts, res):
        scores = []
        for id in gts.keys():
            hypo = res[id][0]              # جمله تولیدی
            refs = gts[id]                 # لیست جملات مرجع
            # تبدیل به embedding
            hypo_emb = self.model.encode(hypo, convert_to_tensor=True)
            ref_embs = self.model.encode(refs, convert_to_tensor=True)
            # محاسبه بیشترین شباهت بین hypo و refs
            sim = util.cos_sim(hypo_emb, ref_embs).max().item()
            scores.append(sim)

        # میانگین شباهت کل
        avg_score = sum(scores)/len(scores)
        return avg_score, scores

    def method(self):
        return "SemanticSim"
