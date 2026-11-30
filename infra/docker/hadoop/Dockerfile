# HDFS (namenode / datanode) cho máy ARM64 — port từ archive/v1-poc:hadoop/.
# apache/hadoop chỉ phát hành image amd64; jar Hadoop không phụ thuộc kiến trúc nên chép nguyên /opt/hadoop
# sang JRE arm64 (Hadoop 3.4 chạy Java 11). Thư viện native (libhadoop) không có → Hadoop tự dùng bản Java.
FROM apache/hadoop:3.4.1 AS dist
FROM eclipse-temurin:11-jre-jammy
# chỉ chép phần HDFS cần (bỏ YARN/MapReduce/tools/doc ~1 GB)
COPY --from=dist /opt/hadoop/bin /opt/hadoop/bin
COPY --from=dist /opt/hadoop/sbin /opt/hadoop/sbin
COPY --from=dist /opt/hadoop/libexec /opt/hadoop/libexec
COPY --from=dist /opt/hadoop/etc /opt/hadoop/etc
COPY --from=dist /opt/hadoop/share/hadoop/common /opt/hadoop/share/hadoop/common
COPY --from=dist /opt/hadoop/share/hadoop/hdfs /opt/hadoop/share/hadoop/hdfs
RUN mkdir -p /opt/hadoop/share/hadoop/yarn /opt/hadoop/share/hadoop/mapreduce \
    && useradd -u 1000 -m hadoop && mkdir -p /data && chown hadoop /data
ENV HADOOP_HOME=/opt/hadoop HADOOP_CONF_DIR=/opt/hadoop/etc/hadoop PATH=/opt/hadoop/bin:$PATH \
    HADOOP_LOG_DIR=/tmp/hadoop-logs
COPY core-site.xml hdfs-site.xml /opt/hadoop/etc/hadoop/
COPY entrypoint.sh /entrypoint.sh
USER hadoop
ENTRYPOINT ["/entrypoint.sh"]
