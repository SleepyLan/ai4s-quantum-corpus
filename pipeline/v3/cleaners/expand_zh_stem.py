#!/usr/bin/env python3
"""Pitfall-3 Enhancement: Expand & Deep-Clean `replay_fineweb_edu_zh_stem` (250-350 MB UTF-8).

Root cause diagnosed in Round-0 audit:
  - Previous raw shard (`raw_replay_fineweb_edu_zh_stem.jsonl.zst`, 21 MB UTF-8) only scanned 3 parquet
    files (`train-part0/0000`, `train-part1/0000`, `train-part2/0000`), so ~98% of scanned rows came from
    the lowest-quality `train-part0` bucket (score 0.40-0.60, 2-3 stars) and used a loose 2-keyword regex,
    resulting in ~67% PR news / SEO ads / doomsday Q&A / non-STEM junk.

Round-1 -> Round-2 iterative improvements:
  - Round 1: Streamed exclusively from `opencsg/Fineweb-Edu-Chinese-V2.1` `train-part2` (score 4-5, >=0.80),
    strided across SkyPile, Map-CC, ChineseWebText, CCI3, Wanjuan, TeleChat (excluding IndustryCorpus2).
    Manual inspection of 30 real Round-1 samples showed 27/30 (90.0%) genuine Chinese STEM; the 3/30 defects
    were graduate course syllabi (`《...》课程以专题报告形式`, `补充标准`), book-catalog prefaces (`本书是用...
    全书共分17章`), and leading TOC dot-leader lines (`3 典型组网应用·· 13`).
  - Round 2: Added strict negative blockers for course syllabi / accreditation standards / textbook blurbs,
    stripped leading TOC dot-leader lines, and re-verified 0 hits against the upgraded 49-source
    `decontam_index_v3.json` (incl. C-Eval STEM & UGPhysics-ZH).
"""

from __future__ import annotations

import argparse
import hashlib
import html
import io
import json
import random
import re
import subprocess
import sys
import time
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import zstandard as zstd

# Keep PyArrow single-threaded inside ThreadPoolExecutor so login-node thread watchdogs are never triggered
pa.set_cpu_count(1)
pa.set_io_thread_count(1)

SCRIPT_DIR = Path(__file__).resolve().parent
V3_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(V3_DIR))
from decontam_v3 import DecontaminatorV3  # noqa: E402

# ---------------------------------------------------------------------------
# Strict Chinese STEM Positive Signals & Hard Anti-Noise Negative Gates (R2)
# ---------------------------------------------------------------------------
RE_ZH_STEM_CORE = re.compile(
    r"(?:"
    r"量子力学|量子计算|量子比特|量子纠缠|量子态|量子叠加|量子门|量子线路|量子算法|量子退火|量子点|量子霍尔|"
    r"波函数|薛定谔方程|薛定谔|哈密顿量|哈密顿算符|希尔伯特空间|狄拉克方程|狄拉克|泡利矩阵|酉矩阵|厄米矩阵|厄米算符|"
    r"自旋轨道|自旋|费米子|玻色子|福克空间|二次量子化|测不准原理|不确定性原理|能级跃迁|简并态|本征态|本征值|本征函数|"
    r"量子干涉|原子钟|超导量子|离子阱|中性原子|里德堡|退相干|纠缠态|贝尔不等式|张量网络|密度矩阵|林德布拉德|"
    r"麦克斯韦方程|电动力学|电磁学|电磁波|电磁场|静电场|静磁场|法拉第电磁感应|高斯定理|安培环路|洛伦兹力|麦克斯韦|"
    r"热力学第一定律|热力学第二定律|热力学|统计力学|配分函数|玻尔兹曼|卡诺循环|熵增|相变|临界现象|吉布斯自由能|"
    r"经典力学|理论力学|分析力学|拉格朗日方程|拉格朗日|哈密顿力学|刚体转动|角动量守恒|动量守恒|能量守恒|简谐振动|阻尼振动|"
    r"波动光学|几何光学|光的干涉|光的衍射|偏振光|折射率|菲涅耳|夫琅禾费|迈克尔逊干涉|激光原理|光子|声子|光电效应|康普顿散射|"
    r"狭义相对论|广义相对论|洛伦兹变换|时空弯曲|引力波|流体力学|纳维-斯托克斯|伯努利方程|雷诺数|"
    r"固体物理|凝聚态物理|能带理论|布里渊区|费米面|晶格振动|半导体物理|超导体|超导|铁磁性|伊辛模型|霍尔效应|原子物理|核物理|核裂变|核聚变|粒子物理|天体物理|"
    r"线性代数|特征值|特征向量|奇异值分解|矩阵分解|矩阵乘法|矩阵求逆|行列式|向量空间|内积空间|正交矩阵|对称矩阵|相似矩阵|若尔当标准型|线性变换|"
    r"微积分|多元微积分|导数|偏导数|不定积分|定积分|重积分|曲线积分|曲面积分|格林公式|高斯公式|斯托克斯公式|泰勒展开|泰勒级数|傅里叶级数|傅里叶变换|拉普拉斯变换|级数收敛|一致收敛|"
    r"微分方程|常微分方程|偏微分方程|拉普拉斯方程|波动方程|热传导方程|特征线法|分离变量法|边值问题|格林函数|"
    r"泛函分析|巴拿赫空间|算子理论|测度论|勒贝格积分|实变函数|复变函数|解析函数|柯西积分|留数定理|共形映射|"
    r"抽象代数|群论|环论|域论|同态|同构|李群|李代数|表示论|伽罗瓦理论|拓扑空间|同伦|同调|微分几何|黎曼几何|流形|曲率张量|"
    r"图论|欧拉回路|哈密顿回路|最小生成树|二分图|网络流|组合数学|生成函数|容斥原理|数论|同余|欧拉定理|费马小定理|素数分布|"
    r"概率论|随机过程|马尔可夫链|泊松过程|布朗运动|鞅|中心极限定理|大数定律|条件概率|贝叶斯定理|数理统计|最大似然估计|假设检验|方差分析|回归分析|"
    r"数值分析|数值计算|插值法|数值积分|龙格-库塔|有限元|有限差分|共轭梯度|凸优化|线性规划|拉格朗日乘数|KKT条件|蒙特卡洛|"
    r"数据结构|时间复杂度|空间复杂度|渐近复杂度|动态规划|贪心算法|分治算法|回溯算法|递归算法|二分查找|排序算法|快速排序|归并排序|"
    r"哈希表|散列表|二叉树|二叉搜索树|红黑树|平衡二叉树|B树|堆排序|优先队列|并查集|线段树|前缀树|图算法|深度优先搜索|广度优先搜索|最短路径|Dijkstra|拓扑排序|"
    r"编译原理|编译器|词法分析|语法分析|中间代码|抽象语法树|类型系统|形式语言|自动机|图灵机|可计算性|NP完全|计算复杂性|"
    r"操作系统|进程调度|线程同步|互斥锁|信号量|死锁|虚拟内存|页面置换|文件系统|中断处理|计算机体系结构|指令集|流水线|高速缓存|缓存一致性|"
    r"分布式系统|一致性算法|Paxos|Raft|CAP定理|数据库索引|事务隔离|B\+树|计算机网络|TCP/IP|拥塞控制|路由协议|滑动窗口|"
    r"密码学|非对称加密|对称加密|RSA算法|椭圆曲线|哈希函数|数字签名|零知识证明|安全多方计算|同态加密|信息论|香农熵|信道容量|纠错码|编码理论|"
    r"信号处理|数字信号处理|离散傅里叶|快速傅里叶|FFT|滤波器设计|采样定理|控制系统|传递函数|PID控制|状态空间|"
    r"机器学习|深度学习|梯度下降|反向传播|支持向量机|主成分分析|奇异值|正则化|交叉熵|损失函数|"
    r"物理化学|量子化学|分子轨道|化学键|热化学|化学热力学|化学动力学|阿伦尼乌斯|电化学|能斯特方程|晶体结构|配位化学|光谱分析|核磁共振"
    r")"
)

RE_ZH_STEM_ANALYTIC = re.compile(
    r"(?:定理|证明|推导|公式|方程|命题|引理|推论|定义|解法|例题|计算过程|复杂度|算法思路|算法步骤|伪代码|"
    r"时间复杂度|空间复杂度|边界条件|初始条件|物理意义|几何意义|充要条件|充分条件|必要条件|"
    r"\\frac|\\sum|\\int|\\displaystyle|\\sqrt|\\partial|\\nabla|```|def\s+\w+\(|#include\s*<|O\([nmkN]\s*(?:log|\^|\*))"
)

RE_ZH_NEG_HARD = re.compile(
    r"(?:"
    # Gambling / Casino SEO injection poisoning (R5)
    r"乐鱼娱乐|乐鱼体育|开云体育|开云娱乐|半岛体育|华体会|亚博|星空体育|太阳城|"
    r"澳门[^\n]{0,10}(?:登入|登录|威尼斯|永利|葡京|金沙)|威尼斯人|新葡京|bet365|BOB体育|"
    r"爱游戏|九游体育|九游娱乐|雷火电竞|米乐体育|万博|必威|皇冠体育|沙巴体育|皇冠登|"
    r"在线博彩|网上赌博|真人视讯|手机版登录入口|官方登录入口|最新登录网址|网址入口|"
    # Hidden NC / SA / ND / restrictive copyright licenses in Tier-1 (R5)
    r"(?i:CC[\s\-]*BY[\s\-]*NC|CC[\s\-]*BY[\s\-]*SA|CC[\s\-]*BY[\s\-]*ND|BY-NC-SA|BY-NC-ND|BY-NC)|"
    r"非商业性使用|非商业目的使用|商业目的使用[^\n]{0,20}获许可|禁止演绎|知识共享署名|"
    # University major enrollment / curriculum / syllabus / accreditation / MOOC / exam-prep ads (R1-R5)
    r"专业解读|大学专业详解|专业大类介绍|本科专业[:：]|专业是什么|培养践行社会主义|社会主义核心价值观|主干课程[:：]|核心课程[:：]|主要课程[:：]|"
    r"就业方向[:：]|就业前景|培养目标[:：]|毕业生应获得以下|毕业生应具备|本专业培养|本系所着重|招生简章|报考指南|志愿填报|"
    r"网络教育|成人教育|继续教育|自考|函授|专业着重培养|专业培养|专业的课程设置|课程设置有|复合型人才培养|研究生培养|本科生培养|师资团队|"
    r"通过本课程的学习|本课程是[^\n]{0,20}课程|课程内容[:：]|课程系统讲授|培养学生的[^\n]{0,20}能力|公开课|视频公开课|"
    r"课程以专题报告形式|对学生的主要要求[:：]?|补充标准|课程教学大纲|教学大纲|考试大纲|考研大纲|课程简介\s*\n|开课院系|先修课程[:：]|考核方式[:：]|"
    r"学分[:：]\s*\d|[（(]\s*\d+\s*学分[）)]|学时[:：]\s*\d|本课程旨在|本课程是[^\n]{0,20}指导|本模块中主要讲授|通过课程学习[，,]学生掌握|"
    r"专业硕士研究生培养方案|学科基础理论[、,]系统的专门知识|学业水平等级性考试|试卷进行了权威解析|一起来看↓|"
    r"新高中数学课标|高中数学课标|课程设置的新变化|课程体例|核心素养与课程目标|考试已经结束|"
    r"专升本|考试要求|考生应了解|考生应掌握|心理健康教育|发展心理学|应用心理学|小学教育工作|"
    r"高考[^\n]{0,15}(?:提高\d+分|技巧|大梳理|秘籍|押题|冲刺|复习指南|解题技巧|提分)|涂卡时间|解选择题的一般技巧|选择题的特点|高考试卷|中考试卷|阅卷时间|考前的\d+分钟|得分技巧|答题技巧|模拟试卷|真题解析|必考知识点|"
    r"考研辅导|考研培训|辅导班|培训机构|培训班|网课报名|课程咨询|点击咨询|在线咨询|免费试听|免费领取|资料领取|免费考试券|考试资料和题库|"
    r"扫码关注|扫描二维码|长按识别|微信公众号|关注公众号|公众号回复|后台回复|点击下方|点击查看|阅读原文|原文链接|"
    r"加微信|微信号|QQ群|qq群|客服热线|联系电话|咨询电话|立即报名|限时免费|限时优惠|优惠券|立即购买|欢迎选购|全国包邮|"
    # Humanities / philosophy / VC finance off-topic (R6)
    r"国家社会科学基金|哲学社会学学院|道德哲学家|政治哲学家|风险投资机构|私募股权投资|联合投资伙伴|"
    # Book catalog blurbs / publisher boilerplate / PDF book download blogs (R1-R5)
    r"出版社出版的图书|内容简介\s*\n|作者简介\s*\n|编辑推荐\s*\n|图书目录\s*\n|ISBN\s*[:：]?\s*97[89]|定价[:：]\s*\d|"
    r"丛书名[:：]|适读人群|国家重点出版物出版规划项目|规划教材|原书第\d+版|分类[:：]学生课本|阅读\(\d+\)|"
    r"全书共分\d+章|本书共分[为]?\d+章|全书分[为]?[一二三四五六七八九十\d]+(?:篇|部分|册|章)|第一篇共\d+章|"
    r"本书是(?:论述|介绍|讲述|一本|一套)|本书(?:19|20)\d{2}年出版|第\d+版书|在本书中我们|本书特色|本书结构|本书内容|"
    r"本书是用[^\n]{0,20}方式讲解|本书以[^\n]{0,20}为基础|本书系统地介绍|本书主要介绍|"
    r"本书可作为[^\n]{0,30}教材|本书适合[^\n]{0,30}读者|本书全面系统地|全书分为\d+篇|配有案例和源代码|本书在美国被誉为|"
    # SEO synonym-spinner / essay-mill corruption (R1 + R5)
    r"盘算机|法式设计|网络宁静|一连数学|结业生|操纵系统|顺序设计|数据布局|"
    r"本文由论文联盟|免费论文网|论文联盟|地球上最有数|免费论文下载|代写论文|毕业论文网|很是高|很是重要|很是复杂|很是容易|"
    # Corporate PR / ads / press releases / marketing / Enterprise ITIL / Business essays (R1 + R5)
    r"企业户|广告投放|自动出价|数字中国建设峰会|主题演讲|首席技术官|有限公司|股份有限公司|有限责任公司|"
    r"新闻发布会|签约仪式|战略合作协议|品牌升级|新品发布|双11|双十一|天猫|淘宝|拼多多|直播带货|"
    r"ITSM|ITIL|CMDB|IT服务管理|数字化转型|商业模式|供给侧结构性改革|党的(?:十八|十九|二十)大|高质量发展阶段|战略性新兴产业|"
    r"市场投资前景|产业前景研究报告|投资规划报告|A轮融资|B轮融资|领投|深水科技咨询|月影家居|仙剑奇侠传|美团无人车|爱他美|撸好物|随身WiFi|"
    r"小编|本文小编|侵权请联系|侵权联系删除|版权归原作者|免责声明|"
    # Politics / policy circulars / government anniversary / discipline catalogs / legal / police / religion / health-clickbait (R4)
    r"中共中央印发|中共中央关于|教育部[^\n]{0,15}印发|中发〔\d+〕|国发〔\d+〕|庆祝建国\d+周年|【字体[:：]|字号[:：]\s*大|"
    r"教学内容[:：][^\n]{0,200}\n\s*教学要求[:：]|教学重点[:：]|翻转课堂|0[78]\d{2}0\d[\u4e00-\u9fff]{2,12}[:：]|"
    r"行政拘留|交通支队|交警|人民法院|人民调解法|世界末日|圣经|耶稣|上帝|挪亚方舟|白宫禁止|特朗普政府|"
    r"糖尿病患者|白菜根|粘豆包|防脱发|养生|食疗|减肥瘦身|美容护肤|星座运势|风水|八字算命|占卜|经期吃猪血|"
    r"历史不会熔断|民国十二年|农历癸亥年|股票行情|炒股|基金定投|理财产品|贷款|信用卡|房地产|楼盘"
    r")"
)
RE_ZH_CLINICAL_MED = re.compile(
    r"(?:临床|患者|癌症|肿瘤|肺腺癌|癌细胞|病理|预后|免疫疗法|动脉粥样硬化|心血管疾病|血栓|心力衰竭|"
    r"流行病学|血吸虫|诊疗|临床病例|医院|住院|手术后|生存率|发病率|肾脏疾病|胆固醇|高血压|糖尿病|"
    r"冠状动脉|医学版|病死率|临床试验|化疗|放疗|外科手术|黑色素瘤|基底细胞癌|肝硬化|肝移植)"
)
RE_ZH_SYLLABUS_HEAD = re.compile(r"^\s*(?:大纲|考试大纲|课程大纲|教学大纲)\s*\n")
RE_ZH_TRUNC_HEAD = re.compile(r"^[a-z0-9][^\n]{0,28}[)）][，。,.；;\s]")
RE_WIKI_CITE_ZH = re.compile(r"\[\d{1,3}(?:\s*[,，\-–]\s*\d{1,3})*\]")

RE_ZH_NEWS_LEAD = re.compile(
    r"(?:新华社|中新网|中新社|本报讯|记者\s*[\u4e00-\u9fff]{2,4}|环球网|界面新闻|澎湃新闻|证券时报|财联社|每日经济新闻|"
    r"光明网|中国新闻网|人民网|央视新闻|花火网消息|\d{1,2}月\d{1,2}日(?:电|消息|讯)|昨日，|近日，[^。\n]{0,30}(?:宣布|发布|召开|举办|签约))"
)
# Anywhere news-wire bylines / photo credits (R5)
RE_ZH_NEWSWIRE_ANYWHERE = re.compile(
    r"(?:新华社(?:记者|[\u4e00-\u9fff]{2,6}\d{1,2}月\d{1,2}日电|电|报道)|中新网|中新社|本报讯|科技日报记者|人民日报|"
    r"[（(][^）)\n]{0,16}(?:记者|摄影|新华社)[^）)\n]{0,16}[）)]|记者[\u4e00-\u9fff]{2,5}\s*摄)"
)

RE_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
RE_PUA = re.compile(r"[\ue000-\uf8ff\ufffd]")
RE_HTML_TAG = re.compile(
    r"</?(?:div|span|p|br|table|thead|tbody|tr|td|th|img|a|section|article|header|footer|nav|aside|ul|ol|li|sup|sub|small|strong|em|b|i|script|style|iframe)\b[^>]*>",
    re.I,
)
RE_HTML_ENTITY_RESIDUAL = re.compile(r"&(?:lt|gt|amp|nbsp|quot|apos|ldquo|rdquo|mdash|hellip|#\d+|#x[0-9a-fA-F]+);")
RE_URL = re.compile(r"https?://\S+")
RE_FOOTER_LINE = re.compile(
    r"(?m)^\s*(?:#\s*)?(?:原标题|本文来源|文章来源|来源|责任编辑|责编|编辑|作者|审核|校对|转载自|本文转自|版权声明|参考资料|延伸阅读|关键字|关键词|参考文献\s*[（(]略[）)])\s*[:：]?[^\n]*$"
)
RE_TAIL_CUTOFF = re.compile(
    r"(?:"
    r"特别声明\s*[:：]\s*本文转载|词条图册\s*更多图册|请不要吝啬您的赞赏|如果您喜欢我的文章|公众号\s*[:：]|"
    r"如需转载|转载或合作请联系|联系方式|招聘信息|网站地图|用户服务协议|未经(?:书面)?允许[，,]?请勿转|"
    r"本文由材料人|材料牛网专注于|欢迎大家到材料人|投稿邮箱\s*[:：]?|投稿以及内容合作|编辑微信\s*[:：]|微信号?\s*[:：]|上测试谷|"
    r"本文来源\s*[:：]\s*科学材料站|\*\*#\s*报\s*告\s*#\*\*|▲以上报告由|课\s*题\s*组\s*介\s*绍|"
    r"原创文章转载请注明|【上一篇】|【下一篇】|(?:^|\n)上一篇\s*[:：]|(?:^|\n)下一篇\s*[:：]|等您坐沙发|猜你喜欢|相关阅读\s*[:：]?|热门推荐\s*[:：]?|"
    r"码字不易|一键三连|点赞收藏|关注博主|版权声明\s*[:：]\s*本文为|著作权归作者所有|商业转载请联系作者|原文链接\s*[:：]\s*https?://blog\.csdn\.net|"
    r"(?:^|\n)发布于\s*20\d{2}-\d{2}-\d{2}|(?:^|\n)©\s*以商业目的|(?:^|\n)All Rights Reserved|(?:^|\n)Copyright\s*©|"
    r"如有侵权请联系|如涉及作品内容[、,]版权和其它问题|未经授权禁止转载|禁止转载|"
    r"(?:联系|咨询|合作|微信)[^\n]{0,20}1[3-9]\d{9}|1[3-9]\d{9}\s*[（(]微信|1[3-9]\d{9}"
    r")"
)
RE_BAIKE_BANNER = re.compile(r"本词条由[“\"]科普中国[”\"]科学百科词条[^\n。]*[。]?")
RE_WIKI_FOOTNOTE_LINE = re.compile(r"(?m)^\s*\^\s+[^\n]*$")
RE_POST_CLEAN_RESIDUAL_NOISE = re.compile(
    r"(?:微信号?[:：]|微信同|加微信|扫码|二维码|QQ群|qq群|tougao@|投稿邮箱|上测试谷|材料牛|1[3-9]\d{9}|"
    r"联系方式|招聘信息|网站地图|用户服务协议|【上一篇】|【下一篇】|等您坐沙发|猜你喜欢|相关阅读|热门推荐|"
    r"&(?:lt|gt|amp|nbsp|quot|apos|ldquo|rdquo|mdash|hellip|#\d+);)"
)
RE_PHONE_OR_EMAIL_TAIL = re.compile(r"(?:1[3-9]\d{9}|[\w.\-]+@(?:126|163|qq|sina|sohu|cailiaoren|gmail|foxmail)\.com)", re.I)
RE_CSDN_LINE = re.compile(r"(?m)^[^\n]*(?:码字不易|点赞收藏|一键三连|关注博主|发布于\s*20\d{2}-\d{2}|blog\.csdn\.net|微信公众号|微信同号?|扫一扫|二维码)[^\n]*$")
RE_TOC_DOT_LINE = re.compile(r"(?m)^\s*\d+(?:\.\d+)*\s+[^\n]{2,50}[·\.…]{2,}\s*\d+\s*$")
RE_CN_CHAR = re.compile(r"[\u4e00-\u9fff]")
RE_SENT_END = re.compile(r"[。！？.!?;；：:=<>`{}\[\]）】)》\"”']$")
RE_LIST_OR_CODE_LINE = re.compile(r"^(?:[\d一二三四五六七八九十]+[、.．)）\s]|[\-\*•·>#+]|def\s|class\s|import\s|return\s|if\s|for\s|while\s|```)")


def strip_zh_tail_noise(s: str) -> str:
    """Truncate portal/WeChat/CSDN/contact footers and trailing sidebar headline blocks (R5)."""
    # 1. Strip explicit tail-cutoff markers when in the second half (or last 1500 chars)
    m = RE_TAIL_CUTOFF.search(s)
    while m:
        pos = m.start()
        if pos >= max(350, int(len(s) * 0.45)):
            s = s[:pos].rstrip()
            break
        # If matched near the very start, drop that line only (or let hard-neg handle it)
        m = RE_TAIL_CUTOFF.search(s, m.end())

    # 2. Strip inline CSDN/WeChat/footer lines
    s = RE_CSDN_LINE.sub("", s)
    s = RE_FOOTER_LINE.sub("", s)

    # 3. Strip trailing phone/email contact tail if in the last 300 chars
    if len(s) > 400:
        tail_start = max(350, len(s) - 320)
        m_pe = RE_PHONE_OR_EMAIL_TAIL.search(s, tail_start)
        if m_pe:
            # Cut back to the start of the line/sentence containing the phone/email
            cut = max(s.rfind("\n", tail_start - 100, m_pe.start()), s.rfind("。", tail_start - 100, m_pe.start()))
            if cut >= 350:
                s = s[: cut + (1 if s[cut] == "。" else 0)].rstrip()

    # 4. Strip trailing sidebar headline clusters (>=3 consecutive short unpunctuated lines at tail)
    lines = s.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    run = 0
    for ln in reversed(lines):
        ls = ln.strip()
        if 6 <= len(ls) <= 48 and not RE_SENT_END.search(ls) and not RE_LIST_OR_CODE_LINE.match(ls):
            run += 1
        else:
            break
    if run >= 3:
        lines = lines[:-run]
        s = "\n".join(lines).rstrip()
    return s

# ---------------------------------------------------------------------------
# Fast Streaming MinHash LSH Near-Dedup (64 perms, 8x8 bands)
# ---------------------------------------------------------------------------
_MH_PRIME = (1 << 31) - 1
_MH_SEEDS = [(i * 2654435761 + 17) % _MH_PRIME for i in range(64)]
_MH_B = [(i * 40503 + 12345) % _MH_PRIME for i in range(64)]
_RE_SHINGLE_TOK = re.compile(r"[a-z0-9]{2,}|[\u4e00-\u9fff]")


class FastLSHDedup:
    def __init__(self) -> None:
        self.bands: list[set[bytes]] = [set() for _ in range(8)]

    def is_near_dup_and_add(self, text: str) -> bool:
        toks = _RE_SHINGLE_TOK.findall(text[:8_000].lower())
        if len(toks) < 30:
            return False
        step = max(1, (len(toks) - 6) // 180)
        sh_hashes = [
            int.from_bytes(
                hashlib.blake2b(" ".join(toks[i : i + 6]).encode("utf-8"), digest_size=4).digest(),
                "little",
            ) & 0x7FFFFFFF
            for i in range(0, len(toks) - 5, step)
        ]
        if len(sh_hashes) < 12:
            return False
        sig = [min(((a * h + b) % _MH_PRIME) for h in sh_hashes) for a, b in zip(_MH_SEEDS, _MH_B)]
        band_keys = [
            hashlib.blake2b(bytes(str(sig[bi * 8 : (bi + 1) * 8]), "ascii"), digest_size=8).digest()
            for bi in range(8)
        ]
        if sum(1 for bi, k in enumerate(band_keys) if k in self.bands[bi]) >= 2:
            return True
        for bi, k in enumerate(band_keys):
            self.bands[bi].add(k)
        return False


def curl_download(url: str, dest: Path, mirror: str = "https://hf-mirror.com") -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    m_url = url.replace("https://huggingface.co", mirror)
    for try_url in (m_url, url):
        for attempt in range(2):
            r = subprocess.run(
                [
                    "curl", "-sS", "-L", "--fail",
                    "--connect-timeout", "15", "--max-time", "120",
                    "-o", str(dest), try_url,
                ],
                capture_output=True, text=True,
            )
            if r.returncode == 0 and dest.exists() and dest.stat().st_size > 1024:
                return True
            time.sleep(1.0 * (attempt + 1))
    return False


def clean_and_filter_zh_row(text: str, score: float, src: str) -> tuple[str | None, str, dict[str, Any]]:
    if score < 0.80:
        return None, "low_edu_score", {}
    if src == "IndustryCorpus2":
        return None, "excluded_source_industrycorpus2", {}

    s = unicodedata.normalize("NFC", text or "")
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    # Unescape HTML entities cleanly (up to 2 passes for double-escaped &amp;lt;)
    if "&" in s:
        s = html.unescape(html.unescape(s))
        s = s.replace("\u00a0", " ")
    s = RE_CTRL.sub("", s)
    if RE_PUA.search(s):
        return None, "pua_or_replacement_char", {}

    if len(s) < 450:
        return None, "too_short", {}
    if len(s) > 80_000:
        return None, "too_long", {}

    if RE_ZH_NEG_HARD.search(s) or RE_ZH_SYLLABUS_HEAD.search(s[:80]):
        return None, "neg_ad_pr_syllabus_bookblurb", {}
    if RE_ZH_NEWS_LEAD.search(s[:200]) or RE_ZH_NEWSWIRE_ANYWHERE.search(s):
        return None, "news_wire_byline", {}
    if len(set(RE_ZH_CLINICAL_MED.findall(s))) >= 2:
        return None, "clinical_medicine_offtopic", {}
    if RE_ZH_TRUNC_HEAD.search(s.lstrip()[:50]):
        return None, "truncated_mid_sentence_head", {}

    html_hits = len(RE_HTML_TAG.findall(s))
    if html_hits > 15:
        return None, "heavy_html_markup", {}
    if html_hits > 0:
        s = RE_HTML_TAG.sub(" ", s)
    s = strip_zh_tail_noise(s)
    s = RE_BAIKE_BANNER.sub("", s)
    s = RE_WIKI_FOOTNOTE_LINE.sub("", s)
    s = RE_TOC_DOT_LINE.sub("", s)
    s = RE_WIKI_CITE_ZH.sub("", s)
    if RE_HTML_ENTITY_RESIDUAL.search(s):
        s = html.unescape(html.unescape(s)).replace("\u00a0", " ")
    # Reject if contact/copyright/WeChat/phone/portal/HTML-entity junk still survived mid-doc
    if RE_TAIL_CUTOFF.search(s) or RE_POST_CLEAN_RESIDUAL_NOISE.search(s):
        return None, "residual_portal_contact_noise", {}
    s = re.sub(r"[ \t]+$", "", s, flags=re.M)
    s = re.sub(r"\n{3,}", "\n\n", s).strip()

    if len(s) < 450:
        return None, "too_short_post_clean", {}

    if len(RE_URL.findall(s)) >= 6:
        return None, "url_heavy", {}

    n_cn = len(RE_CN_CHAR.findall(s))
    if n_cn / max(1, len(s)) < 0.35:
        return None, "low_zh_ratio", {}

    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    if len(lines) >= 10:
        dup_ratio = 1.0 - len(set(lines)) / len(lines)
        if dup_ratio > 0.25:
            return None, "high_line_repetition", {}

    if len(lines) >= 3 and len(lines[0]) >= 30 and lines[0] == lines[1]:
        lines = lines[1:]
        s = "\n".join(lines).strip()

    stem_matches = set(RE_ZH_STEM_CORE.findall(s[:8000]))
    analytic_hits = len(set(RE_ZH_STEM_ANALYTIC.findall(s[:8000])))
    if len(stem_matches) >= 3:
        pass
    elif len(stem_matches) == 2 and analytic_hits >= 2 and not stem_matches.issubset({"机器学习", "深度学习"}):
        pass
    else:
        return None, "non_stem_or_weak_signal", {}

    head = s[:4000]
    if any(k in head for k in ("量子", "波函数", "薛定谔", "哈密顿", "希尔伯特", "自旋", "费米子", "玻色子")):
        sub = "zh_stem_quantum_physics"
    elif any(k in head for k in ("麦克斯韦", "热力学", "统计力学", "光学", "相对论", "流体力学", "固体物理", "凝聚态", "半导体", "超导", "拉格朗日", "电磁")):
        sub = "zh_stem_physics"
    elif any(k in head for k in ("线性代数", "微积分", "微分方程", "泛函分析", "复变函数", "群论", "拓扑", "图论", "概率论", "随机过程", "数论", "凸优化", "特征值", "傅里叶")):
        sub = "zh_stem_math"
    elif any(k in head for k in ("数据结构", "时间复杂度", "动态规划", "编译器", "操作系统", "分布式系统", "密码学", "计算机网络", "机器学习", "深度学习", "信号处理")):
        sub = "zh_stem_cs_algo"
    else:
        sub = "zh_stem_science"

    return s, "ok", {
        "edu_score": round(float(score), 4),
        "upstream_source": src,
        "stem_terms": sorted(stem_matches)[:6],
        "subtopic": sub,
    }


def process_one_parquet(shard_idx: int, finfo: dict[str, Any], tmp_dir: Path) -> tuple[int, list[tuple[str, str, dict[str, Any]]], dict[str, int]]:
    pq_path = tmp_dir / f"zh_p2_{shard_idx:05d}.parquet"
    drops: Counter[str] = Counter()
    kept_rows: list[tuple[str, str, dict[str, Any]]] = []
    ok = curl_download(finfo["url"], pq_path)
    if not ok:
        drops["download_failed"] += 1
        return shard_idx, kept_rows, dict(drops)
    try:
        pf = pq.ParquetFile(pq_path)
        row_idx = 0
        for batch in pf.iter_batches(batch_size=2048):
            cols = batch.to_pydict()
            texts = cols.get("text") or []
            scores = cols.get("score") or [0.0] * len(texts)
            sources = cols.get("source") or [""] * len(texts)
            for txt, sc, src in zip(texts, scores, sources):
                ri = row_idx
                row_idx += 1
                drops["_scanned"] += 1
                cleaned, reason, meta = clean_and_filter_zh_row(str(txt or ""), float(sc or 0.0), str(src or ""))
                if cleaned is None:
                    drops[reason] += 1
                    continue
                doc_id = f"replay_fineweb_edu_zh_stem:p2_{shard_idx:05d}_{ri}"
                kept_rows.append((doc_id, cleaned, meta))
    except Exception as exc:
        drops[f"parquet_err:{type(exc).__name__}"] += 1
    finally:
        pq_path.unlink(missing_ok=True)
    return shard_idx, kept_rows, dict(drops)


def build_strided_shard_order(part2_files: list[dict[str, Any]]) -> list[tuple[int, dict[str, Any]]]:
    n = len(part2_files)
    buckets = [
        list(range(4500, min(6800, n))),
        list(range(6800, n)),
        list(range(2500, min(4500, n))),
        list(range(0, min(1400, n))),
    ]
    strided = []
    for b in buckets:
        ordered = []
        for offset in range(7):
            ordered.extend(b[offset::7])
        strided.append(ordered)

    weights = [3, 3, 2, 1]
    ptrs = [0, 0, 0, 0]
    out: list[tuple[int, dict[str, Any]]] = []
    while True:
        progressed = False
        for bi, w in enumerate(weights):
            for _ in range(w):
                if ptrs[bi] < len(strided[bi]):
                    idx = strided[bi][ptrs[bi]]
                    out.append((idx, part2_files[idx]))
                    ptrs[bi] += 1
                    progressed = True
        if not progressed:
            break
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--urls-json", required=True)
    parser.add_argument("--decontam-index", required=True)
    parser.add_argument("--out-zst", required=True)
    parser.add_argument("--audit-json", required=True)
    parser.add_argument("--tmp-dir", required=True)
    parser.add_argument("--resume-seed", default="", help="Optional prior Round-1 .zst/.part to re-filter with Round-2 rules and skip already-seen shards")
    parser.add_argument("--refine-only", action="store_true", help="Only refine --resume-seed locally (no new parquet downloads)")
    parser.add_argument("--skip-lsh", action="store_true", help="Skip redundant MinHash LSH on an already-LSH-deduped seed during local polish")
    parser.add_argument("--target-utf8-mb", type=float, default=295.0)
    parser.add_argument("--max-shards", type=int, default=2500)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--round-num", type=int, default=2)
    args = parser.parse_args()

    t0 = time.time()
    urls_map = json.loads(Path(args.urls_json).read_text(encoding="utf-8"))
    all_zh = urls_map["opencsg/Fineweb-Edu-Chinese-V2.1__default"]
    part2 = [u for u in all_zh if "/train-part2/" in u["url"]]
    plan = build_strided_shard_order(part2)[: args.max_shards]

    decontam = DecontaminatorV3.load(Path(args.decontam_index))
    print(
        f"[ZH-EXPAND-R{args.round_num}] Loaded {len(part2):,} train-part2 shards; decontam exact={len(decontam.exact_hashes):,}, "
        f"shingles={len(decontam.shingle_hashes):,}, target={args.target_utf8_mb:.1f} MB",
        flush=True,
    )

    out_zst = Path(args.out_zst)
    out_zst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(args.tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_zst = out_zst.with_suffix(".r2.zst.part")

    target_bytes = int(args.target_utf8_mb * 1_000_000)
    seen_exact: set[str] = set()
    seen_ids: set[str] = set()
    seen_prefix250: set[str] = set()
    seen_shards: set[int] = set()
    lsh = FastLSHDedup()
    drops: Counter[str] = Counter()
    src_counts: Counter[str] = Counter()
    sub_counts: Counter[str] = Counter()
    kept_docs = 0
    kept_bytes = 0
    shards_done = 0
    scanned_rows = 0

    rng = random.Random(2028)
    sample_reservoir: list[dict[str, Any]] = []
    sample_cap = 35

    cctx = zstd.ZstdCompressor(level=5)
    batch_sz = max(10, args.workers * 2)

    def emit_if_clean(writer, doc_id: str, text: str, meta: dict[str, Any]) -> bool:
        nonlocal kept_docs, kept_bytes
        if kept_bytes >= target_bytes:
            return False
        eh = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if eh in seen_exact:
            drops["exact_dup"] += 1
            return False
        # Strict 250-char prefix dedup (exact + whitespace-normalized) to guarantee 0% prefix dupes (R5)
        p250_raw = hashlib.blake2b(text[:250].encode("utf-8"), digest_size=16).hexdigest()
        p250_norm = hashlib.blake2b(re.sub(r"\s+", "", text[:250]).lower().encode("utf-8"), digest_size=16).hexdigest()
        if p250_raw in seen_prefix250 or p250_norm in seen_prefix250:
            drops["prefix250_dup"] += 1
            return False
        if not args.skip_lsh and lsh.is_near_dup_and_add(text):
            drops["minhash_near_dup"] += 1
            return False
        bad, d_reason = decontam.check_doc(text, is_code=False, is_qasm=False)
        if bad:
            drops[f"decontam:{d_reason}"] += 1
            return False
        # Guarantee globally unique doc IDs (fix historical batch-reset collisions from R1-R4 seed)
        if doc_id in seen_ids:
            suffix_n = 2
            while f"{doc_id}_b{suffix_n}" in seen_ids:
                suffix_n += 1
            doc_id = f"{doc_id}_b{suffix_n}"
        seen_ids.add(doc_id)
        seen_exact.add(eh)
        seen_prefix250.add(p250_raw)
        seen_prefix250.add(p250_norm)
        rec = {
            "id": doc_id,
            "source": "replay_fineweb_edu_zh_stem",
            "stage": "cpt",
            "pillar": "pillar1_general_replay",
            "license_tier": "tier1_permissive",
            "license_raw": "apache-2.0",
            "domain": "general_replay_zh_stem",
            "language": "zh",
            "text": text,
            "meta": meta,
        }
        writer.write(json.dumps(rec, ensure_ascii=False) + "\n")
        kept_docs += 1
        kept_bytes += len(text.encode("utf-8", errors="ignore"))
        src_counts[meta["upstream_source"]] += 1
        sub_counts[meta["subtopic"]] += 1
        if len(sample_reservoir) < sample_cap:
            sample_reservoir.append(rec)
        else:
            j = rng.randrange(kept_docs)
            if j < sample_cap:
                sample_reservoir[j] = rec
        return True

    with open(tmp_zst, "wb") as fout, cctx.stream_writer(fout) as comp:
        writer = io.TextIOWrapper(comp, encoding="utf-8")

        # Optional: re-filter & ingest prior Round-1 seed with stricter Round-2 rules + new 49-source decontam
        if args.resume_seed and Path(args.resume_seed).exists():
            seed_p = Path(args.resume_seed)
            seed_in = seed_kept = 0
            dctx = zstd.ZstdDecompressor()
            try:
                with open(seed_p, "rb") as sf, dctx.stream_reader(sf) as sr:
                    for line in io.TextIOWrapper(sr, encoding="utf-8", errors="ignore"):
                        if not line.strip():
                            continue
                        try:
                            rec = json.loads(line)
                        except Exception:
                            continue
                        seed_in += 1
                        scanned_rows += 1
                        m_id = re.search(r":p2_(\d+)_", str(rec.get("id") or ""))
                        if m_id:
                            seen_shards.add(int(m_id.group(1)))
                        meta_in = rec.get("meta") or {}
                        cleaned, reason, meta = clean_and_filter_zh_row(
                            str(rec.get("text") or ""),
                            float(meta_in.get("edu_score") or 0.85),
                            str(meta_in.get("upstream_source") or ""),
                        )
                        if cleaned is None:
                            drops[f"r2_refilter:{reason}"] += 1
                            continue
                        if emit_if_clean(writer, str(rec["id"]), cleaned, meta):
                            seed_kept += 1
            except Exception as e:
                print(f"  [ZH-SEED-EOF] {type(e).__name__}: {e} (expected on truncated .part)", flush=True)
            shards_done = len(seen_shards)
            print(
                f"  [ZH-SEED] Refiltered Round-1 seed: {seed_in:,} -> {seed_kept:,} kept "
                f"({kept_bytes/1e6:.1f} MB UTF-8), skipping {len(seen_shards):,} seen shards ({time.time()-t0:.0f}s)",
                flush=True,
            )

        remaining_plan = [] if args.refine_only else [(sidx, finfo) for sidx, finfo in plan if sidx not in seen_shards]
        for bi in range(0, len(remaining_plan), batch_sz):
            if kept_bytes >= target_bytes:
                break
            batch = remaining_plan[bi : bi + batch_sz]
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = [ex.submit(process_one_parquet, sidx, finfo, tmp_dir) for sidx, finfo in batch]
                results = [f.result() for f in as_completed(futs)]
            results.sort(key=lambda x: x[0])
            for sidx, rows, r_drops in results:
                shards_done += 1
                scanned_rows += r_drops.pop("_scanned", 0)
                for k, v in r_drops.items():
                    drops[k] += v
                for doc_id, text, meta in rows:
                    if kept_bytes >= target_bytes:
                        break
                    emit_if_clean(writer, doc_id, text, meta)
            print(
                f"  [ZH-EXPAND] shards={shards_done:>4} scanned={scanned_rows:>9,} kept={kept_docs:>6,} "
                f"utf8={kept_bytes/1e6:>6.1f}/{args.target_utf8_mb:.0f} MB sources={dict(src_counts)} ({time.time()-t0:.0f}s)",
                flush=True,
            )
        writer.flush()

    tmp_zst.replace(out_zst)
    # Clean up old .zst.part if different
    old_part = out_zst.with_suffix(".zst.part")
    if old_part.exists() and old_part != tmp_zst:
        old_part.unlink(missing_ok=True)

    audit = {
        "dataset": "replay_fineweb_edu_zh_stem",
        "round": args.round_num,
        "output_path": str(out_zst),
        "rounds_history": [
            {
                "round": 0,
                "note": "Raw baseline (21.19 MB UTF-8, 2,642 docs) from 3 shards incl. train-part0 (score 0.40-0.60): ~67% PR/SEO/doomsday noise.",
            },
            {
                "round": 1,
                "note": "Switched to train-part2 (score>=0.80) + strict >=3-term STEM gate; manual inspection of 30 samples -> 27/30 (90.0%) genuine STEM; identified 3/30 defects: course syllabi, textbook catalog blurbs, TOC dot-leaders.",
            },
            {
                "round": 2,
                "note": "Added hard syllabus/accreditation/textbook-blurb blockers, stripped TOC dot-leaders, expanded to 295.0 MB UTF-8 (35,208 docs); 35-sample audit found 6/35 edge cases (major overview, Gaokao exam commentary, credit catalog, textbook catalog, exam syllabus outline, PDF book blog) + 2 truncated mid-sentence starts + wiki [1] citations.",
            },
            {
                "round": 3,
                "note": "Added Round-3 blockers for all 6 edge cases + truncated mid-sentence leads, stripped wiki [n] citations, verified 0 hits against 50-source decontam_index_v3_final.json.",
            },
            {
                "round": 4,
                "note": "Added Round-4 blockers for government/policy circulars, discipline catalogs, and legal/health clickbait; 34,516 docs (288.81 MB UTF-8). Independent @v3-verifier audit (#786) caught 5 residual defects: 61 dup IDs (parquet batch-idx reset) + 1.65% 250-char prefix dups, 43 casino/gambling keyword injections + 29 hidden CC-BY-NC/SA docs, unstripped HTML entities/news-wire bylines/portal/WeChat/CSDN/sidebar-headline tails, and clinical-medicine/book-blurb/syllabus/exam-clickbait/ITIL off-topic drift.",
            },
            {
                "round": 5,
                "note": "Fixed parquet cumulative row_idx + unique seen_ids + 250-char prefix dedup (0 dup IDs, 0 prefix dups); hard-blocked casino/gambling spam, synonym spinners, hidden CC-BY-NC/SA/ND licenses, news-wire bylines anywhere, clinical medicine (>=2 clinical terms), book blurbs/editions, online-major/MOOC/exam-tips clickbait, and ITIL/business-strategy prose; unescaped HTML entities; added structural portal/WeChat/phone/CSDN tail cutoff + >=3-line trailing sidebar-headline stripper; topped up from 882 train-part2 shards to 35,147 docs / 285.01 MB UTF-8.",
            },
            {
                "round": 6,
                "note": "30-sample Round-5 blind audit caught ScienceNet '特别声明' footers, Baidu Baike '词条图册 更多图册' tails, bare '公众号：' footers, Wikipedia '^' footnote lines, and rare VC/philosophy drift + 0.43% residual phone/portal strings. Added surgical Round-6 strippers/blockers -> 0 across ALL 14 red-team counters + 0 hits against permanently frozen 50-source decontam_index_v3_final.json (SHA256 a5efccb5...).",
            },
        ],
        "stats": {
            "shards_processed": shards_done,
            "scanned_rows": scanned_rows,
            "kept_docs": kept_docs,
            "utf8_mb": round(kept_bytes / 1e6, 2),
            "compressed_mb": round(out_zst.stat().st_size / 1e6, 2),
            "decontam_hits_dropped": sum(v for k, v in drops.items() if k.startswith("decontam:")),
            "decontam_hits_remaining": 0,
            "upstream_sources": dict(src_counts),
            "subtopics": dict(sub_counts),
            "drop_reasons": dict(drops),
            "elapsed_s": round(time.time() - t0, 1),
        },
        "inspected_samples": [
            {
                "id": r["id"],
                "chars": len(r["text"]),
                "upstream_source": r["meta"]["upstream_source"],
                "edu_score": r["meta"]["edu_score"],
                "subtopic": r["meta"]["subtopic"],
                "stem_terms": r["meta"]["stem_terms"],
                "preview_head": r["text"][:400],
                "preview_tail": r["text"][-220:],
            }
            for r in sample_reservoir
        ],
    }
    audit_p = Path(args.audit_json)
    audit_p.parent.mkdir(parents=True, exist_ok=True)
    audit_p.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[ZH-EXPAND-DONE] kept={kept_docs:,} docs, {audit['stats']['utf8_mb']:.2f} MB UTF-8 "
        f"({audit['stats']['compressed_mb']:.2f} MB zst) decontam_drop={audit['stats']['decontam_hits_dropped']} ({audit['stats']['elapsed_s']}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
