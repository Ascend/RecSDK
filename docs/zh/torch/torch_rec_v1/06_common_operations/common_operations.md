# 常用操作<a name="ZH-CN_TOPIC_0000002336148977"></a>

本文档介绍Rec SDK Torch的常用操作，包括查看安装与卸载记录、修改历史命令的保存数量与时间戳、将历史命令记录到自定义文件，适用于在容器中安装和运行Rec SDK Torch的用户。

## 查看Rec SDK Torch安装与卸载记录<a name="ZH-CN_TOPIC_0000002302389324"></a>

Rec SDK Torch为Wheel包格式，安装、卸载日志记录在系统history中。

**查看安装、卸载的历史记录<a name="section1220492120526"></a>**

当注销系统或者退出容器（Rec SDK Torch通常是在容器中安装、运行）时会将history中的历史命令记录保存到`~/.bash_history`文件中，直接查看`~/.bash_history`文件即可找到Rec SDK Torch安装、卸载记录。

**修改历史记录的保存数量<a name="section56389529527"></a>**

在Linux系统中，history命令默认保存最新的1000条命令。如果需要修改保存的命令数量，比如只保留200条历史命令，则可以在“/etc/profile”文件中修改HISTSIZE环境变量。修改方法如下：

- 使用编辑器（如vim编辑器）修改。
- 使用sed直接修改，命令如下：

    `sed -i 's/^HISTSIZE=number/HISTSIZE=newNumber/' /etc/profile`

    其中，**number**表示修改前的命令数量，**newNumber**表示修改后的命令数量。以保存的命令数量从1000改为200为例：

    ```bash
    sed -i 's/^HISTSIZE=1000/HISTSIZE=200/' /etc/profile
    ```

修改完成之后需要执行**source /etc/profile**命令使环境变量生效。

**修改历史命令文件时间戳<a name="section18178420544"></a>**

如果需要在历史命令文件中有时间戳记录，可以在“/etc/profile”中添加如下配置：

```bash
HISTTIMEFORMAT='%F %T '
```

添加完成之后需要执行**source /etc/profile**命令使环境变量生效。添加时间戳之后，history命令结果如下所示：

```output
2025-08-18 10:01:57 pip3 install XXX-none-linux_x86_64.whl --force-reinstall
2025-08-18 10:01:57 pip3 install XXX-none-linux_x86_64.whl --force-reinstall
2025-08-18 10:04:37 history | grep "pip3 install"
2025-08-18 10:10:17 history | grep "pip3 install"
```

此外，如果需要将历史命令记录在自定义文件中，可以在“/etc/profile”中设置HISTFILE环境变量，设置完成之后执行**source /etc/profile**命令使环境变量生效。比如：

```bash
HISTDIR=~/log/RecSDK_Torch   # 配置历史命令记录保存文件
HISTFILE="$HISTDIR/RecSDK.log"
mkdir -p $HISTDIR
chmod 750 $HISTDIR
touch $HISTFILE
chmod 640 $HISTFILE
USER_IP=`who -u am i 2>/dev/null| awk '{print $NF}'|sed -e 's/[()]//g'`
if [ -z $USER_IP ]
then
  USER_IP=`hostname`
fi
export HISTTIMEFORMAT="%F %T $USER_IP:`whoami` "    # history命令显示格式：时间、IP、用户名、执行命令
PROMPT_COMMAND=' { date "+%Y-%m-%d %T - $(history 1 | { read x cmd; echo "$cmd"; })"; } >> $HISTFILE'    # 实时将history命令写到配置的文件里
```

其中日志文件路径为“\~/log/RecSDK\_Torch”，请保证磁盘空间足够，日志文件设置权限为640。
