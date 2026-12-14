"""Create per-sample QD statistics and diameter/height plots from the original files."""
from pathlib import Path
import csv, json, math
from statistics import mean, median, stdev
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.chart import ScatterChart, Series, Reference
from openpyxl.chart.axis import ChartLines
from openpyxl.chart.shapes import GraphicalProperties
from openpyxl.drawing.line import LineProperties

BASE=Path(__file__).resolve().parents[2]/'量子ドットのTEM解析'
OUT=Path(__file__).resolve().parent
SOURCES={'1537':BASE/'Kimura_QD_results_merged.csv','1541':BASE/'1541_10nm_5nm_Jun.csv','1542':BASE/'1542.xlsx'}
COLORS={'1537':'009E73','1541':'D55E00','1542':'0072B2'}
MARKERS={'1537':'o','1541':'^','1542':'s'}
SYMBOLS={'1537':'circle','1541':'triangle','1542':'square'}
FONTPATH='/mnt/c/Windows/Fonts/meiryo.ttc'
fontManager.addfont(FONTPATH)
plt.rcParams.update({'font.family':FontProperties(fname=FONTPATH).get_name(),'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})

all_data={}
for sample,path in SOURCES.items():
    if path.suffix=='.csv':
        with path.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.reader(f))
    else:
        orig=load_workbook(path,data_only=True)
        rows=[list(r) for r in orig['1542'].iter_rows(values_only=True)]
    header=rows[0]
    indices={name:header.index(name) for name in ('Label','Image','D_nm','h_nm','h_over_D')}
    records=[]; group=''
    for row_number,row in enumerate(rows[1:],2):
        if not any(v is not None and str(v).strip() for v in row):continue
        if sample=='1541' and len(row)>15 and str(row[15] or '').strip():
            group=str(row[15]).strip()
            assert group in ('10nm','5nm')
        vals=[row[indices[k]] for k in ('D_nm','h_nm','h_over_D')]
        assert all(v is not None and str(v).strip() for v in vals),(sample,row_number)
        vals=list(map(float,vals))
        assert all(math.isfinite(v) and v>0 for v in vals),(sample,row_number)
        records.append({'sample':sample,'group':group,'image':row[indices['Image']],'label':row[indices['Label']],'D':vals[0],'h':vals[1],'a':vals[2],'source_row':row_number})
    assert records
    assert len({(r['image'],r['label']) for r in records})==len(records)
    all_data[sample]=records
assert [len(all_data[k]) for k in SOURCES]==[27,39,36]

HEAD=['サンプル','測定点数','画像数','項目','単位','平均値','中央値','標準偏差（標本, n−1）','最小値','最大値']
METRICS=[('直径','D','nm'),('高さ','h','nm'),('アスペクト比（高さ／直径）','a','無次元')]
def summarize(name,records):
    output=[]
    for label,key,unit in METRICS:
        v=[r[key] for r in records]
        output.append([name,len(v),len({r['image'] for r in records}),label,unit,mean(v),median(v),stdev(v),min(v),max(v)])
    return output
summary=[row for sample,records in all_data.items() for row in summarize(sample,records)]
subgroups=[row for g in ('10nm','5nm') for row in summarize('1541 / '+g,[r for r in all_data['1541'] if r['group']==g])]
for filename,rows in [('1537_1541_1542_比較統計.csv',summary),('1541_区分別統計.csv',subgroups)]:
    with (OUT/filename).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f);writer.writerow(HEAD);writer.writerows(rows)
DATA_HEAD=['サンプル','資料内区分','画像ファイル','量子ドットID','直径 D (nm)','高さ h (nm)','アスペクト比 h/D','元資料行番号']
DATA_KEYS=['sample','group','image','label','D','h','a','source_row']
with (OUT/'1537_1541_1542_測定データ.csv').open('w',encoding='utf-8-sig',newline='') as f:
    writer=csv.writer(f);writer.writerow(DATA_HEAD)
    for records in all_data.values():writer.writerows([[r[k] for k in DATA_KEYS] for r in records])

# Publication/export figures: identical limits on all diameter/height axes.
def setup(ax):
    ax.set_xlim(0,45);ax.set_ylim(0,8)
    ax.set_xticks(range(0,46,5));ax.set_yticks(range(0,9))
    ax.set_xlabel('直径 D (nm)',fontsize=12,labelpad=8)
    ax.set_ylabel('高さ h (nm)',fontsize=12,labelpad=8)
    ax.grid(True,color='#E2E8EF',linewidth=.8,zorder=0)
def draw(ax,sample):
    records=all_data[sample]
    ax.scatter([r['D'] for r in records],[r['h'] for r in records],s=53,c='#'+COLORS[sample],marker=MARKERS[sample],edgecolors='white',linewidths=.7,alpha=.82,zorder=3,label=f'{sample} (n = {len(records)})')
def save(fig,name):
    for ext in ('png','pdf'):fig.savefig(OUT/f'{name}.{ext}',dpi=300,facecolor='white')
    plt.close(fig)
fig,ax=plt.subplots(figsize=(9.4,6.4),layout='constrained')
setup(ax);draw(ax,'1537');ax.set_title('量子ドットの直径と高さ（1537）',fontsize=18,pad=18);ax.legend(loc='upper left',framealpha=.95)
save(fig,'1537_直径高さ_散布図')
fig,ax=plt.subplots(figsize=(10,6.6),layout='constrained')
setup(ax)
for sample in SOURCES:draw(ax,sample)
ax.set_title('量子ドットの直径と高さ：サンプル比較',fontsize=18,pad=18);ax.legend(loc='upper left',framealpha=.95)
save(fig,'1537_1541_1542_比較散布図')
fig,axes=plt.subplots(1,3,figsize=(14.8,4.8),layout='constrained')
for ax,sample in zip(axes,SOURCES):
    setup(ax);draw(ax,sample);ax.set_title(f'{sample}（n = {len(all_data[sample])}）',fontsize=15,pad=12)
fig.suptitle('量子ドットの直径と高さ（全サンプル共通の軸範囲）',fontsize=17)
save(fig,'1537_1541_1542_サンプル別散布図')

# Excel: real editable XY charts plus data and statistics in separate sheets.
w=Workbook();ss=w.active;ss.title='比較統計'
ss.append(HEAD)
for row in summary:ss.append(row)
cs=w.create_sheet('比較散布図');single=w.create_sheet('1537散布図');panels=w.create_sheet('サンプル別散布図')
datasheets={}
for sample,records in all_data.items():
    ds=w.create_sheet(sample+'データ');datasheets[sample]=ds;ds.append(DATA_HEAD)
    for r in records:ds.append([r[k] for k in DATA_KEYS])
    ds.freeze_panes='E2';ds.auto_filter.ref=f'A1:H{len(records)+1}'
    for col,width in {'A':13,'B':16,'C':47,'D':18,'E':21,'F':21,'G':24,'H':18}.items():ds.column_dimensions[col].width=width
    for row in ds.iter_rows(min_row=2,min_col=5,max_col=7):
        for cell in row:cell.number_format='0.000'
sub=w.create_sheet('1541区分別統計');sub.append(HEAD)
for row in subgroups:sub.append(row)
for sheet in (ss,sub):
    sheet.freeze_panes='F2';sheet.auto_filter.ref=f'A1:J{sheet.max_row}'
    for col,width in {'A':20,'B':13,'C':12,'D':34,'E':13,'F':19,'G':19,'H':30,'I':18,'J':18}.items():sheet.column_dimensions[col].width=width
    for row in sheet.iter_rows(min_row=2,min_col=6,max_col=10):
        for cell in row:cell.number_format='0.0000'
for sheet in (ss,sub,*datasheets.values()):
    for cell in sheet[1]:
        cell.font=Font(name='メイリオ',bold=True,color='FFFFFF');cell.fill=PatternFill('solid',fgColor='245982')
    sheet.row_dimensions[1].height=28
    for row in sheet.iter_rows(min_row=2):
        for c in row:
            c.font=Font(name='メイリオ',size=11)
            if c.row%2==0:c.fill=PatternFill('solid',fgColor='EFF5FA')
    sheet.sheet_view.showGridLines=False

def excel_chart(samples,title,width=25,height=16):
    chart=ScatterChart();chart.title=title;chart.scatterStyle='marker';chart.style=13
    chart.x_axis.title='直径 D (nm)';chart.y_axis.title='高さ h (nm)'
    chart.x_axis.scaling.min=0;chart.x_axis.scaling.max=45;chart.x_axis.majorUnit=5
    chart.y_axis.scaling.min=0;chart.y_axis.scaling.max=8;chart.y_axis.majorUnit=1
    for axis in (chart.x_axis,chart.y_axis):
        axis.numFmt='0';axis.tickLblPos='nextTo';axis.majorTickMark='out';axis.minorTickMark='none'
        axis.majorGridlines=ChartLines(spPr=GraphicalProperties(ln=LineProperties(solidFill='E2E8EF',w=6350)))
    for sample in samples:
        ds=datasheets[sample];last=len(all_data[sample])+1
        ser=Series(Reference(ds,min_col=6,min_row=2,max_row=last),Reference(ds,min_col=5,min_row=2,max_row=last),title=f'{sample} (n = {last-1})')
        ser.marker.symbol=SYMBOLS[sample];ser.marker.size=7
        ser.marker.graphicalProperties.solidFill=COLORS[sample];ser.marker.graphicalProperties.line.solidFill='FFFFFF'
        ser.graphicalProperties.line.noFill=True;ser.smooth=False;chart.series.append(ser)
    chart.legend.position='b';chart.width=width;chart.height=height
    return chart
for sheet,title,samples in [(cs,'量子ドットの形状：サンプル比較',list(SOURCES)),(single,'量子ドットの直径と高さ（1537）',['1537'])]:
    sheet['A1']=title;sheet['A1'].font=Font(name='メイリオ',size=18,bold=True,color='17365D')
    sheet['A2']='横軸：直径 D (nm)、縦軸：高さ h (nm)。区分間のデータは混合せず個別に集計。'
    sheet.add_chart(excel_chart(samples,title),'A4');sheet.sheet_view.showGridLines=False
    sheet.sheet_properties.pageSetUpPr.fitToPage=True
    sheet.page_setup.orientation='landscape';sheet.page_setup.paperSize=sheet.PAPERSIZE_A4;sheet.page_setup.fitToWidth=1;sheet.page_setup.fitToHeight=1
    sheet.print_area='A1:O38'
for sample,anchor in zip(SOURCES,('A3','L3','W3')):panels.add_chart(excel_chart([sample],sample,width=17,height=13),anchor)
panels['A1']='全サンプル共通：直径 0–45 nm、高さ 0–8 nm';panels.sheet_view.showGridLines=False
method=w.create_sheet('集計方法')
notes=[
'3つのサンプルを別々に集計。1537：27点、1541：39点、1542：36点。',
'1537の資料名はKimura_QD_results_merged.csv。ユーザーの指定に基づきサンプル1537として扱います。',
'直径=D_nm、高さ=h_nm、アスペクト比=h_over_D の元資料記載値。アスペクト比は再計算していません。',
'空白行のみ除外し、すべての測定点を同じ重みで集計。外れ値除外や画像ごとの平均化は行っていません。',
'標準偏差は標本標準偏差（分母 n−1）。統計量は小数第4位まで表示。CSVでは丸め前の値を保存。',
'1541の比較統計は同ファイル内の10nm（26点）と5nm（13点）を合わせた39点。区分別の結果は別シートに保存。',
'各測定点の画像名・ID・元資料行番号は各データシートを参照。画像内で複数点を測定しています。',
'比較散布図・サンプル別散布図は直径0–45 nm、高さ0–8 nmで共通。',
'数値の一致だけでは重複と判定せず保持。1537のQD_1とQD_4（Camera 500 kx Ceta 0004）は別位置の記録。',
'集計結果は測定された量子ドットの記述統計。サンプル間の統計的検定は行っていません。',
]+[f'{sample} 元資料：{path}' for sample,path in SOURCES.items()]
for note in notes:method.append([note])
method.column_dimensions['A'].width=140
for row in method:
    row[0].font=Font(name='メイリオ',size=11)
ss['A13']='アスペクト比=h_over_Dの記載値。標準偏差は標本標準偏差（n−1）。'
ss['A14']='1541は10nm・5nmの計39点。区分別集計は「1541区分別統計」参照。'
xlsx=OUT/'1537_1541_1542_形状比較.xlsx';w.save(xlsx)

# Check exported series ranges, record counts and summary values against the sources.
check=load_workbook(xlsx,data_only=True)
for sample,records in all_data.items():
    ds=check[sample+'データ'];assert ds.max_row==len(records)+1
    for i,r in enumerate(records,2):assert [ds.cell(i,c).value for c in (5,6,7)]==[r['D'],r['h'],r['a']]
assert len(check['比較散布図']._charts[0].series)==3
for i,row in enumerate(summary,2):
    for c in range(6,11):assert math.isclose(check['比較統計'].cell(i,c).value,row[c-1],abs_tol=1e-12)
(OUT/'集計方法.txt').write_text('\n'.join(notes)+'\n',encoding='utf-8')
print(json.dumps({'statistics':summary,'outputs':[p.name for p in OUT.iterdir()]},ensure_ascii=False))
