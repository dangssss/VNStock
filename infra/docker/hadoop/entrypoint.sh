#!/usr/bin/env bash
# namenode: format lần đầu (volume rỗng) rồi chạy foreground · datanode: chạy foreground.
set -e
case "$1" in
  namenode)
    if [ ! -d /data/nn/current ]; then
      echo "Formatting HDFS namenode (lần đầu)"
      hdfs namenode -format -nonInteractive -clusterId vnstock-lake
    fi
    exec hdfs namenode ;;
  datanode) exec hdfs datanode ;;
  *) exec "$@" ;;
esac
