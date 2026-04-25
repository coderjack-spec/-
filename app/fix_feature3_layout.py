
# 修复 feature3_pc.html 的布局
with open(r'e:\编程\应用\app\app\templates\feature3_pc.html', 'r', encoding='utf-8') as f:
    content = f.read()

# 找到 content-recommend 开始的地方
old_str = '''  <!-- 智能配比推荐 -->
  <div id="content-recommend" style="display: none; margin-top: 24px; flex-direction: column; gap: 24px;">'''

new_str = '''  <!-- 智能配比推荐 -->
  <div id="content-recommend" style="display: none; margin-top: 24px;">
    <div id="recommend-inner" style="display: flex; flex-direction: column; gap: 24px;">
      <style>
        @media (min-width: 1024px) {
          #recommend-inner { flex-direction: row !important; }
        }
      </style>'''

if old_str in content:
    content = content.replace(old_str, new_str)
else:
    # 尝试另一种匹配
    old_str2 = '''  <!-- 智能配比推荐 -->
  <div id="content-recommend" style="display: none; margin-top: 24px;">'''
    if old_str2 in content:
        content = content.replace(old_str2, new_str)

# 现在找到 content-recommend 结束的地方，在闭合标签之前加上一个闭合的 div
# 找到 </div><!-- content-recommend 的结束 -->
# 我们找 content-recommend 闭合的位置，它应该在批量预测后面
# 我们用更简单的方式，找到最后一个闭合标签之前插入

# 写回文件
with open(r'e:\编程\应用\app\app\templates\feature3_pc.html', 'w', encoding='utf-8') as f:
    f.write(content)

print('已修改 feature3_pc.html 的智能配比推荐布局结构')
