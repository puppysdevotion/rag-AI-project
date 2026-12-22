import csv
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from pathlib import Path
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc') if Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc').exists() else FontProperties(family='Microsoft YaHei')
a=list(csv.DictReader(open('results/summary.csv',encoding='utf-8-sig')))
ix=[0,1,3,5,6,7,8,11,13,14]
labels=['BM25','TF-IDF','轻量混合重排','轻量混合＋证据规则','BGE-M3','BGE 混合融合','BGE 混合＋启发式','BGE 混合＋正文语义','BGE 混合＋交叉编码器','交叉编码器＋扩展']
fig,axes=plt.subplots(1,2,figsize=(12,6.5))
fig.subplots_adjust(left=.24,right=.96,bottom=.14,top=.78,wspace=.21)
fig.text(.035,.91,'混合检索加启发式重排，在 34 道开发题中全部首位命中',fontproperties=font,size=18,color='#173551')
for ax,k,title,lim in zip(axes,['hit1','mean_ms'],['首位命中数（题）','平均检索耗时（毫秒）'],[39,115]):
 ax.set_title(title,fontproperties=font,loc='left',color='#173551',size=13)
 x=[float(a[i][k]) for i in ix]
 ax.barh(range(10),x,color=['#087b75' if i==8 else '#47779b' if i>=6 else '#a4bed1' for i in ix],height=.62)
 ax.set_yticks(range(10),labels if k=='hit1' else ['']*10,fontproperties=font);ax.invert_yaxis();ax.set_xlim(0,lim)
 ax.spines[:].set_visible(False);ax.tick_params(length=0);ax.set_xticks([])
 for i,v in enumerate(x):ax.text(v+.4,i,str(int(v)) if k=='hit1' else f'{v:.2f}',va='center')
fig.text(.035,.045,'首轮实测   /   RTX 5060 Laptop GPU   /   17 份制度、551 个片段   /   选取 10 组，完整 15 组见汇总表',fontproperties=font,color='#456575')
fig.savefig('检索效果与耗时.png',dpi=190)
